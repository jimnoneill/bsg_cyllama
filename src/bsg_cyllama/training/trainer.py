"""
Trainer Module for BSG CyLlama.

Implements the full training loop with adaptive learning rate,
phase transitions, and comprehensive evaluation.
"""

import gc
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Any
from tqdm import tqdm
import numpy as np
import bitsandbytes as bnb
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from peft import get_peft_model, LoraConfig, TaskType

from ..config import Config
from ..models.prompt_generator import Sbert2Prompt
from ..models.evaluator import SemanticEvaluator
from .generation import (
    create_instruction_prompt,
    generate_summary,
    parse_generated_output,
)


class Trainer:
    """
    Training orchestrator for BSG CyLlama.
    
    Handles:
        - Model initialization with LoRA
        - Adaptive learning rate scheduling
        - Phase transitions (breakthrough → fine_tune → convergence)
        - Periodic evaluation and checkpointing
        - Early stopping
    
    Args:
        config: Training configuration
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        evaluator: SemanticEvaluator for computing metrics
    
    Example:
        >>> config = Config()
        >>> trainer = Trainer(config, train_loader, val_loader, evaluator)
        >>> model, prompt_gen = trainer.train()
    """
    
    def __init__(
        self,
        config: Config,
        train_loader: DataLoader,
        val_loader: DataLoader,
        evaluator: SemanticEvaluator,
    ):
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.evaluator = evaluator
        
        # Will be initialized in setup()
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None
        self.prompt_generator: Optional[Sbert2Prompt] = None
        self.optimizer = None
        self.scheduler = None
        self.device = None
        
        # Training state
        self.current_phase = "breakthrough"
        self.best_eval_loss = float('inf')
        self.patience_counter = 0
        self.step_count = 0
        self.loss_history: List[float] = []
        
        # Output directories
        self.output_dir = Path(config.output_dir)
        self.best_model_path = self.output_dir / "best_model"
        self.best_model_path.mkdir(parents=True, exist_ok=True)
    
    def setup(self, sbert_embedding_dim: int = 1024) -> None:
        """
        Initialize model, tokenizer, and optimizer.
        
        Args:
            sbert_embedding_dim: Dimension of SBERT embeddings
        """
        print("🔧 Setting up model and training components...")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        self.tokenizer.model_max_length = 2048
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with memory optimization
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            max_memory={
                0: self.config.max_memory_gpu0,
                1: self.config.max_memory_gpu1
            }
        )
        
        # Apply LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.lora_target_modules,
            bias="none",
        )
        self.model = get_peft_model(self.model, lora_config)
        
        # Initialize prompt generator
        llama_hidden_dim = self.model.config.hidden_size
        self.prompt_generator = Sbert2Prompt(
            sbert_embedding_dim,
            llama_hidden_dim,
            self.config.prompt_length
        )
        
        self.device = next(self.model.parameters()).device
        self.prompt_generator = self.prompt_generator.to(
            self.device, dtype=torch.float16
        )
        
        # Enable training mode
        self.model.train()
        self.prompt_generator.train()
        
        # Collect trainable parameters
        trainable_params = (
            list(filter(lambda p: p.requires_grad, self.model.parameters())) +
            list(self.prompt_generator.parameters())
        )
        
        total_params = sum(p.numel() for p in trainable_params)
        print(f"📊 Total trainable parameters: {total_params:,}")
        
        # Initialize optimizer
        self.optimizer = bnb.optim.AdamW8bit(
            trainable_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(self.config.beta1, self.config.beta2),
            eps=1e-8
        )
        
        # Calculate training steps
        total_batches = len(self.train_loader) * self.config.epochs
        total_steps = total_batches // self.config.gradient_accumulation_steps
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        
        # Initialize scheduler
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
            num_cycles=0.5
        )
        
        # Calculate evaluation points
        self.eval_step_indices = [
            int(total_steps * ratio) for ratio in self.config.eval_steps
        ]
        self.total_steps = total_steps
        
        print(f"🧠 Training Setup:")
        print(f"   📊 Epochs: {self.config.epochs}")
        print(f"   📊 Total steps: {total_steps}")
        print(f"   📊 Warmup steps: {warmup_steps}")
        print(f"   📊 Effective batch size: "
              f"{self.config.batch_size * self.config.gradient_accumulation_steps}")
        print(f"   📊 LoRA rank: {self.config.lora_rank}")
    
    def train(self) -> Tuple[PreTrainedModel, Sbert2Prompt]:
        """
        Execute the full training loop.
        
        Returns:
            Tuple of (trained_model, trained_prompt_generator)
        """
        if self.model is None:
            raise RuntimeError("Call setup() before train()")
        
        trainable_params = (
            list(filter(lambda p: p.requires_grad, self.model.parameters())) +
            list(self.prompt_generator.parameters())
        )
        
        for epoch in range(self.config.epochs):
            print(f"\n=== Epoch {epoch+1}/{self.config.epochs} "
                  f"(Phase: {self.current_phase.upper()}) ===")
            
            epoch_loss = 0.0
            num_batches = 0
            self.optimizer.zero_grad()
            
            pbar = tqdm(
                self.train_loader, 
                desc=f"Training ({self.current_phase})"
            )
            
            for batch_idx, batch in enumerate(pbar):
                embeddings, abstract_summaries, short_summaries, titles = batch
                embeddings = embeddings.to(self.device, dtype=torch.float16)
                
                # Create training targets
                instruction_targets = [
                    create_instruction_prompt(abstract, short, title)
                    for abstract, short, title in zip(
                        abstract_summaries, short_summaries, titles
                    )
                ]
                
                try:
                    # Tokenize targets
                    encoded = self.tokenizer(
                        instruction_targets,
                        return_tensors="pt",
                        padding="max_length",
                        truncation=True,
                        max_length=self.config.max_length_summary,
                        add_special_tokens=False
                    )
                    labels = encoded["input_ids"].to(self.device)
                    attention_mask = encoded["attention_mask"].to(self.device)
                    
                    # Validate token IDs
                    valid_mask = labels < self.tokenizer.vocab_size
                    if not valid_mask.all():
                        labels = torch.where(
                            valid_mask, labels, self.tokenizer.pad_token_id
                        )
                    
                    # Forward pass
                    self.optimizer.zero_grad()
                    
                    prefix_embeds = self.prompt_generator(embeddings)
                    target_embeds = self.model.get_input_embeddings()(labels)
                    inputs_embeds = torch.cat([prefix_embeds, target_embeds], dim=1)
                    
                    # Create attention mask for soft prompts
                    batch_size = inputs_embeds.size(0)
                    prefix_mask = torch.ones(
                        (batch_size, self.config.prompt_length),
                        dtype=torch.long,
                        device=self.device
                    )
                    full_attention_mask = torch.cat(
                        [prefix_mask, attention_mask], dim=1
                    )
                    
                    # Create labels (mask soft prompt positions)
                    prefix_labels = torch.full(
                        (batch_size, self.config.prompt_length),
                        -100,
                        dtype=torch.long,
                        device=self.device
                    )
                    full_labels = torch.cat([prefix_labels, labels], dim=1)
                    
                    # Compute loss
                    self.model.train()
                    self.prompt_generator.train()
                    
                    outputs = self.model(
                        inputs_embeds=inputs_embeds,
                        attention_mask=full_attention_mask,
                        labels=full_labels,
                        use_cache=False
                    )
                    
                    loss = outputs.loss / self.config.gradient_accumulation_steps
                    
                    if torch.isnan(loss) or torch.isinf(loss):
                        continue
                    
                    loss.backward()
                    epoch_loss += loss.item()
                    num_batches += 1
                    
                    # Cleanup
                    del outputs, inputs_embeds, prefix_embeds, target_embeds
                    torch.cuda.empty_cache()
                    
                except Exception as e:
                    self.optimizer.zero_grad()
                    continue
                
                # Gradient accumulation step
                if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        trainable_params, self.config.max_grad_norm
                    )
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.step_count += 1
                    
                    # Log progress
                    if self.step_count % 25 == 0:
                        avg_loss = (epoch_loss / num_batches * 
                                   self.config.gradient_accumulation_steps)
                        lr = self.scheduler.get_last_lr()[0]
                        self.loss_history.append(avg_loss)
                        
                        trend = self._get_loss_trend()
                        pbar.set_postfix({
                            'loss': f'{avg_loss:.4f}',
                            'lr': f'{lr:.2e}',
                            'trend': trend
                        })
                    
                    # Run evaluation
                    if self.step_count in self.eval_step_indices:
                        should_stop = self._run_evaluation(epoch, num_batches, epoch_loss)
                        if should_stop:
                            return self.model, self.prompt_generator
                    
                    # Periodic cleanup
                    if self.step_count % 10 == 0:
                        torch.cuda.empty_cache()
                        gc.collect()
            
            # End of epoch summary
            if num_batches > 0:
                avg_epoch_loss = (epoch_loss / num_batches * 
                                 self.config.gradient_accumulation_steps)
                print(f"Epoch {epoch+1} completed. Average Loss: {avg_epoch_loss:.4f}")
        
        print(f"🏁 Training completed all {self.config.epochs} epochs.")
        return self.model, self.prompt_generator
    
    def _get_loss_trend(self) -> str:
        """Get loss trend indicator."""
        if len(self.loss_history) < 3:
            return "📊"
        
        recent = self.loss_history[-3:]
        if recent[-1] < recent[0]:
            return "📉"
        elif recent[-1] > recent[0]:
            return "📈"
        return "📊"
    
    def _run_evaluation(
        self, 
        epoch: int, 
        num_batches: int, 
        epoch_loss: float
    ) -> bool:
        """
        Run evaluation and handle checkpointing.
        
        Returns:
            True if training should stop (early stopping)
        """
        eval_progress = self.step_count / self.total_steps
        print(f"\n🔍 Evaluation at {eval_progress*100:.1f}% progress...")
        
        semantic_scores = self._evaluate()
        
        current_train_loss = (epoch_loss / num_batches * 
                             self.config.gradient_accumulation_steps)
        current_eval_loss = semantic_scores.get('eval_loss', float('inf'))
        
        print(f"📊 Train Loss: {current_train_loss:.4f} | "
              f"Eval Loss: {current_eval_loss:.4f}")
        print(f"🎯 Semantic Similarity: {semantic_scores['semantic_similarity']:.4f}")
        print(f"📝 Word Overlap: {semantic_scores['word_overlap']:.4f}")
        
        # Phase transitions
        self._check_phase_transition(current_train_loss)
        
        # Checkpointing
        improvement = self.best_eval_loss - current_eval_loss
        if improvement > self.config.early_stopping_min_delta:
            self.best_eval_loss = current_eval_loss
            self.patience_counter = 0
            print(f"💾 New best eval loss: {self.best_eval_loss:.4f}")
            self._save_checkpoint(epoch, semantic_scores)
        else:
            self.patience_counter += 1
            if self.patience_counter >= self.config.early_stopping_patience:
                print(f"🛑 Early stopping! Best eval loss: {self.best_eval_loss:.4f}")
                return True
        
        print()
        self.model.train()
        self.prompt_generator.train()
        
        return False
    
    def _check_phase_transition(self, current_loss: float) -> None:
        """Check and execute phase transitions."""
        if (current_loss < self.config.convergence_threshold and 
            self.current_phase != "convergence"):
            self.current_phase = "convergence"
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.config.final_lr
            print("🎭 PHASE TRANSITION → CONVERGENCE")
        elif (current_loss < self.config.breakthrough_threshold and 
              self.current_phase == "breakthrough"):
            self.current_phase = "fine_tune"
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.config.fine_tune_lr
            print("🎭 PHASE TRANSITION → FINE_TUNE")
    
    @torch.no_grad()
    def _evaluate(self) -> Dict[str, float]:
        """Run evaluation on validation set."""
        self.model.eval()
        self.prompt_generator.eval()
        
        generated_summaries = []
        reference_summaries = []
        eval_losses = []
        
        samples_processed = 0
        num_samples = self.config.eval_samples
        
        for batch in self.val_loader:
            if samples_processed >= num_samples:
                break
            
            embeddings, abstract_summaries, short_summaries, titles = batch
            embeddings = embeddings.to(self.device, dtype=torch.float16)
            batch_size = embeddings.shape[0]
            
            # Compute eval loss
            try:
                instruction_targets = [
                    create_instruction_prompt(abstract, short, title)
                    for abstract, short, title in zip(
                        abstract_summaries, short_summaries, titles
                    )
                ]
                
                encoded = self.tokenizer(
                    instruction_targets,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=self.config.max_length_summary,
                    add_special_tokens=False
                )
                labels = encoded["input_ids"].to(self.device)
                attention_mask = encoded["attention_mask"].to(self.device)
                
                prefix_embeds = self.prompt_generator(embeddings)
                target_embeds = self.model.get_input_embeddings()(labels)
                inputs_embeds = torch.cat([prefix_embeds, target_embeds], dim=1)
                
                bs = inputs_embeds.size(0)
                prefix_mask = torch.ones(
                    (bs, self.config.prompt_length),
                    dtype=torch.long,
                    device=self.device
                )
                full_attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)
                
                prefix_labels = torch.full(
                    (bs, self.config.prompt_length),
                    -100,
                    dtype=torch.long,
                    device=self.device
                )
                full_labels = torch.cat([prefix_labels, labels], dim=1)
                
                outputs = self.model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=full_attention_mask,
                    labels=full_labels,
                    use_cache=False
                )
                eval_losses.append(outputs.loss.item())
            except Exception:
                pass
            
            # Generate samples for semantic evaluation
            for i in range(min(batch_size, num_samples - samples_processed)):
                try:
                    generated_output = generate_summary(
                        embeddings[i:i+1],
                        self.model,
                        self.prompt_generator,
                        self.tokenizer,
                        max_length=self.config.max_length_generation
                    )
                    abstract, _, _ = parse_generated_output(generated_output)
                    generated_summaries.append(abstract)
                    reference_summaries.append(abstract_summaries[i])
                except Exception:
                    generated_summaries.append("Error")
                    reference_summaries.append(abstract_summaries[i])
                
                samples_processed += 1
        
        # Compute metrics
        semantic_scores = {"semantic_similarity": 0.0, "word_overlap": 0.0}
        if generated_summaries and reference_summaries:
            semantic_scores = self.evaluator.evaluate_batch(
                generated_summaries, reference_summaries
            )
        
        semantic_scores["eval_loss"] = np.mean(eval_losses) if eval_losses else 0.0
        
        return semantic_scores
    
    def _save_checkpoint(
        self, 
        epoch: int, 
        metrics: Dict[str, float]
    ) -> None:
        """Save model checkpoint."""
        self.model.save_pretrained(self.best_model_path / "model")
        self.tokenizer.save_pretrained(self.best_model_path / "model")
        torch.save(
            self.prompt_generator.state_dict(),
            self.best_model_path / "prompt_generator.pt"
        )
        torch.save({
            'eval_loss': float(self.best_eval_loss),
            'semantic_similarity': float(metrics['semantic_similarity']),
            'word_overlap': float(metrics['word_overlap']),
            'step': int(self.step_count),
            'epoch': int(epoch + 1),
            'phase': self.current_phase,
        }, self.best_model_path / "best_metrics.pt")
    
    def save_final(self, save_dir: str) -> None:
        """Save final model to specified directory."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        self.model.save_pretrained(save_path / "model")
        self.tokenizer.save_pretrained(save_path / "model")
        torch.save(
            self.prompt_generator.state_dict(),
            save_path / "prompt_generator.pt"
        )
        print(f"💾 Model saved to: {save_path}")


