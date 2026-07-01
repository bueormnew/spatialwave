import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
import time
import os
import math
from tqdm import tqdm
from typing import Optional, Dict

class Trainer:
    """
    Handles autoregressive training of the SpatialWaveModel.
    Manages multi-task optimization (cross-entropy, resonance consistency, energy conservation).
    """
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        train_dataset,
        val_dataset=None,
        device: str = "cpu",
        checkpoint_dir: str = "checkpoints",
        lambda_res: float = 0.1,
        lambda_cons: float = 0.05
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.device = torch.device(device)
        self.checkpoint_dir = checkpoint_dir
        self.lambda_res = lambda_res
        self.lambda_cons = lambda_cons
        
        # Setup cross entropy loss ignoring padding
        self.criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
        
        os.makedirs(checkpoint_dir, exist_ok=True)

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluates the model and computes the total multi-task loss."""
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        
        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                logits, info = self.model(inputs)
                
                # Cross-entropy
                ce_loss = self.criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
                
                # Auxiliary losses
                res_loss = info.get("res_loss", torch.tensor(0.0, device=self.device))
                cons_loss = info.get("cons_loss", torch.tensor(0.0, device=self.device))
                
                # Total multi-task loss
                loss = ce_loss + self.lambda_res * res_loss + self.lambda_cons * cons_loss
                
                total_loss += loss.item() * inputs.size(0)
                total_tokens += inputs.size(0)
                
        avg_loss = total_loss / max(total_tokens, 1)
        perplexity = math.exp(avg_loss) if avg_loss < 50 else float("inf")
        
        return {
            "loss": avg_loss,
            "perplexity": perplexity
        }

    def train(
        self,
        epochs: int = 10,
        batch_size: int = 16,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        save_best: bool = True
    ) -> Dict[str, list]:
        """Trains the model with damped Multi-Task loss objectives."""
        train_loader = DataLoader(self.train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(self.val_dataset, batch_size=batch_size, shuffle=False) if self.val_dataset else None
        
        optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        history = {
            "train_loss": [],
            "train_ppl": [],
            "val_loss": [],
            "val_ppl": [],
            "epoch_time": []
        }
        
        best_val_loss = float("inf")
        
        print(f"Starting training on device: {self.device}")
        
        for epoch in range(1, epochs + 1):
            self.model.train()
            start_time = time.time()
            
            epoch_loss = 0.0
            total_batches = len(train_loader)
            
            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
            for inputs, targets in progress_bar:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                
                logits, info = self.model(inputs)
                
                # Next-token prediction loss
                ce_loss = self.criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
                
                # Multi-task regularizers
                res_loss = info.get("res_loss", torch.tensor(0.0, device=self.device))
                cons_loss = info.get("cons_loss", torch.tensor(0.0, device=self.device))
                
                # Combine losses
                loss = ce_loss + self.lambda_res * res_loss + self.lambda_cons * cons_loss
                
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
                progress_bar.set_postfix({
                    "loss": f"{loss.item():.3f}",
                    "ce": f"{ce_loss.item():.3f}",
                    "res": f"{res_loss.item():.3f}",
                    "cons": f"{cons_loss.item():.3f}"
                })
                
            elapsed_time = time.time() - start_time
            avg_train_loss = epoch_loss / total_batches
            train_perplexity = math.exp(avg_train_loss) if avg_train_loss < 50 else float("inf")
            
            history["train_loss"].append(avg_train_loss)
            history["train_ppl"].append(train_perplexity)
            history["epoch_time"].append(elapsed_time)
            
            metrics_str = f"Epoch {epoch} complete | Time: {elapsed_time:.2f}s | Train Loss: {avg_train_loss:.4f} | Train PPL: {train_perplexity:.2f}"
            
            if val_loader:
                val_metrics = self.evaluate(val_loader)
                val_loss = val_metrics["loss"]
                val_ppl = val_metrics["perplexity"]
                
                history["val_loss"].append(val_loss)
                history["val_ppl"].append(val_ppl)
                metrics_str += f" | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}"
                
                if save_best and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_path = os.path.join(self.checkpoint_dir, "best_checkpoint.pt")
                    self.model.save(best_path)
                    print(f" -> Saved new best model to {best_path}")
            
            checkpoint_path = os.path.join(self.checkpoint_dir, "checkpoint.pt")
            self.model.save(checkpoint_path)
            
            print(metrics_str)
            
        return history
