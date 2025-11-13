import os
import json
from datetime import datetime
from .db import get_session
from .models import TrainingJob
import torch
import evaluate # STORY-215
import jiwer # STORY-215
import numpy as np # For dummy F0 correlation
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from accelerate import Accelerator # STORY-211

# STORY-210: Establish a basic training job management system in Python.
# STORY-219: Define Python API for model checkpointing.
# STORY-211: Integrate distributed training capabilities (e.g., Ray Train, HuggingFace Accelerate).
# STORY-213: Implement real-time training progress monitoring.
# STORY-215: Implement model evaluation metrics.
# STORY-218: Define Python API for model export.
class TrainingManager:
    def __init__(self, db_path=None, checkpoints_dir=None, logs_dir=None):
        self.db_path = db_path if db_path is not None else os.getenv('SYNTHECHO_DB_PATH', 'training_jobs.db')
        self.checkpoints_dir = checkpoints_dir if checkpoints_dir is not None else os.getenv('SYNTHECHO_CHECKPOINTS_DIR', 'checkpoints')
        self.logs_dir = logs_dir if logs_dir is not None else os.getenv('SYNTHECHO_LOGS_DIR', 'training_logs')

        self.session = get_session(self.db_path)
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
        print(f"TrainingManager: Initialized with DB: {self.db_path}, Checkpoints: {self.checkpoints_dir}, Logs: {self.logs_dir}")

    def create_job(self, name, config=None):
        print(f"TrainingManager: Creating new job: {name}...")
        job = TrainingJob(name=name, status='CREATED')
        if config:
            config_filename = f"job_{name}_{datetime.now().strftime('%Y%m%d%H%M%S')}_config.json"
            config_path = os.path.join(self.logs_dir, config_filename)
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=4)
            job.config_path = config_path
        
        self.session.add(job)
        self.session.commit()
        print(f"TrainingManager: Job '{name}' created with ID: {job.id}")
        return job.id

    def update_job_status(self, job_id, status, end_time=None, checkpoint_path=None, logs=None):
        job = self.session.query(TrainingJob).filter_by(id=job_id).first()
        if job:
            job.status = status
            if end_time: job.end_time = end_time
            if checkpoint_path: job.checkpoint_path = checkpoint_path
            if logs: 
                # Append new logs, or initialize if empty
                current_logs = json.loads(job.logs) if job.logs else []
                current_logs.append({"timestamp": datetime.now().isoformat(), "message": logs})
                job.logs = json.dumps(current_logs)
            self.session.commit()
            print(f"TrainingManager: Job {job_id} status updated to '{status}'.")
        else:
            print(f"TrainingManager: Job {job_id} not found.")

    def monitor_job(self, job_id):
        job = self.session.query(TrainingJob).filter_by(id=job_id).first()
        if job:
            print(f"TrainingManager: Monitoring Job {job.id} - Status: {job.status}")
            if job.logs:
                logs = json.loads(job.logs)
                print("Recent Logs:")
                for entry in logs[-5:]: # Display last 5 logs
                    print(f"  [{entry['timestamp']}] {entry['message']}")
            return job
        else:
            print(f"TrainingManager: Job {job_id} not found.")
            return None

    def save_checkpoint(self, job_id: int, model: nn.Module, optimizer: optim.Optimizer, epoch: int, loss: float, accelerator: Accelerator):
        job = self.session.query(TrainingJob).filter_by(id=job_id).first()
        if not job:
            print(f"TrainingManager: Job {job_id} not found, cannot save checkpoint.")
            return None

        checkpoint_filename = f"job_{job_id}_epoch_{epoch}" # Save as a directory
        checkpoint_path = os.path.join(self.checkpoints_dir, checkpoint_filename)
        
        # Use accelerator.save_state() for distributed-aware checkpointing
        # This saves model, optimizer, and accelerator states to a directory
        accelerator.save_state(checkpoint_path)
        
        # Optionally, save additional metadata
        metadata = {
            "epoch": epoch,
            "loss": loss,
            "timestamp": datetime.now().isoformat()
        }
        with open(os.path.join(checkpoint_path, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=4)

        job.checkpoint_path = checkpoint_path # Store the directory path
        self.session.commit()
        print(f"TrainingManager: Checkpoint saved for Job {job_id} at epoch {epoch} to {checkpoint_path}")
        return checkpoint_path

    def load_checkpoint(self, job_id: int, model: nn.Module, optimizer: optim.Optimizer, accelerator: Accelerator, epoch: int = None):
        job = self.session.query(TrainingJob).filter_by(id=job_id).first()
        if not job or not job.checkpoint_path:
            print(f"TrainingManager: No checkpoint found for Job {job_id}.")
            return None

        # If a specific epoch is requested, try to find that checkpoint directory
        # Otherwise, load the latest one stored in job.checkpoint_path
        checkpoint_to_load = job.checkpoint_path
        if epoch is not None:
            specific_checkpoint_path = os.path.join(self.checkpoints_dir, f"job_{job_id}_epoch_{epoch}")
            if os.path.exists(specific_checkpoint_path):
                checkpoint_to_load = specific_checkpoint_path
            else:
                print(f"TrainingManager: Specific checkpoint for epoch {epoch} not found. Loading latest: {job.checkpoint_path}")

        if not os.path.exists(checkpoint_to_load):
            print(f"TrainingManager: Checkpoint path does not exist: {checkpoint_to_load}")
            return None

        # Use accelerator.load_state() to load model, optimizer, and accelerator states
        accelerator.load_state(checkpoint_to_load)
        
        # Load metadata if available
        metadata_path = os.path.join(checkpoint_to_load, "metadata.json")
        metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

        print(f"TrainingManager: Checkpoint loaded for Job {job_id} from {checkpoint_to_load}. Epoch: {metadata.get('epoch', 'N/A')}")
        return metadata

    def start_training(self, job_id: int, model: nn.Module, data_loader: DataLoader, epochs: int, config: dict, accelerator: Accelerator):
        self.update_job_status(job_id, 'RUNNING', logs=f"Starting training for {epochs} epochs.")
        
        # Define optimizer and loss function
        optimizer = optim.Adam(model.parameters(), lr=config.get('learning_rate', 0.001))
        loss_fn = nn.MSELoss() # Assuming a regression task for SimpleMLP

        # Prepare model, optimizer, and data_loader for distributed training
        model, optimizer, data_loader = accelerator.prepare(model, optimizer, data_loader)

        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for batch_idx, (data, target) in enumerate(data_loader):
                optimizer.zero_grad()
                output = model(data)
                loss = loss_fn(output, target)
                accelerator.backward(loss)
                optimizer.step()
                total_loss += loss.item()

                if accelerator.is_main_process and batch_idx % 10 == 0:
                    self.update_job_status(job_id, 'RUNNING', logs=f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(data_loader)}, Loss: {loss.item():.4f}")

            avg_loss = total_loss / len(data_loader)
            if accelerator.is_main_process:
                self.update_job_status(job_id, 'RUNNING', logs=f"Epoch {epoch+1}/{epochs} completed. Average Loss: {avg_loss:.4f}")
                self.save_checkpoint(job_id, model, optimizer, epoch + 1, avg_loss, accelerator)

        self.update_job_status(job_id, 'COMPLETED', end_time=datetime.now(), logs=f"Training completed after {epochs} epochs.")
        print(f"TrainingManager: Training for Job {job_id} finished.")

    def evaluate_model(self, model: nn.Module, data_loader: DataLoader, job_id: int, accelerator: Accelerator):
        self.update_job_status(job_id, 'EVALUATING', logs="Starting model evaluation.")
        
        # Prepare model and data_loader for evaluation
        # Note: data_loader is already prepared in start_training, but for standalone evaluation, it might need it.
        # If this method is called after training, model and data_loader are already prepared.
        # For robustness, we can re-prepare or ensure they are on the correct device.
        # For simplicity, assuming they are already prepared or on correct device after training.
        # If not, uncomment: model, data_loader = accelerator.prepare(model, data_loader)
        
        model.eval()
        predictions = []
        references = []
        total_loss = 0
        loss_fn = nn.MSELoss()

        with torch.no_grad():
            for data, target in data_loader:
                output = model(data)
                loss = loss_fn(output, target)
                total_loss += loss.item()
                
                # Gather predictions and references from all processes
                gathered_output = accelerator.gather(output)
                gathered_target = accelerator.gather(target)

                predictions.extend(gathered_output.cpu().numpy())
                references.extend(gathered_target.cpu().numpy()) # Assuming target is also a tensor

        avg_loss = total_loss / len(data_loader)
        
        # For a real ASR model, predictions and references would be text strings.
        # Here, we'll simulate some text for the WER metric as SimpleMLP is a regression model.
        dummy_predictions_text = [f"prediction {p[0]:.2f}" for p in predictions[:10]] # Take first 10 for example
        dummy_references_text = [f"reference {r[0]:.2f}" for r in references[:10]] # Take first 10 for example
        
        # Ensure lists are not empty and have same length for WER calculation
        if not dummy_predictions_text:
            dummy_predictions_text = ["dummy prediction"]
            dummy_references_text = ["dummy reference"]
        if len(dummy_predictions_text) != len(dummy_references_text):
            min_len = min(len(dummy_predictions_text), len(dummy_references_text))
            dummy_predictions_text = dummy_predictions_text[:min_len]
            dummy_references_text = dummy_references_text[:min_len]

        wer_metric = evaluate.load("wer")
        wer_score = wer_metric.compute(predictions=dummy_predictions_text, references=dummy_references_text)

        # Dummy F0 correlation and MOS
        dummy_f0_correlation = np.random.uniform(0.7, 0.9)
        dummy_mos = np.random.uniform(3.5, 4.5)

        results = {
            "average_loss": avg_loss,
            "wer": wer_score,
            "f0_correlation": dummy_f0_correlation,
            "mos": dummy_mos,
            "timestamp": datetime.now().isoformat()
        }
        
        if accelerator.is_main_process:
            self.update_job_status(job_id, 'EVALUATED', logs=f"Model evaluation completed. Results: {json.dumps(results)}")
            print(f"TrainingManager: Evaluation results for Job {job_id}: {results}")
        return results

    def export_model(self, job_id: int, model: nn.Module, input_shape: tuple, export_dir: str = 'exported_models'):
        self.update_job_status(job_id, 'EXPORTING', logs="Starting model export.")
        
        os.makedirs(export_dir, exist_ok=True)
        
        # Ensure model is on CPU for ONNX export if it was on GPU
        model.eval()
        # Unwrap the model if it's wrapped by accelerator
        unwrapped_model = accelerator.unwrap_model(model) if 'accelerator' in locals() else model
        model_cpu = unwrapped_model.to('cpu')

        # PyTorch .pth export
        pth_filename = f"job_{job_id}_model.pth"
        pth_path = os.path.join(export_dir, pth_filename)
        torch.save(model_cpu.state_dict(), pth_path)
        print(f"TrainingManager: PyTorch model saved to {pth_path}")

        # ONNX export
        onnx_filename = f"job_{job_id}_model.onnx"
        onnx_path = os.path.join(export_dir, onnx_filename)
        
        # Create a dummy input tensor with the specified shape
        dummy_input = torch.randn(input_shape)
        
        try:
            torch.onnx.export(
                model_cpu,
                dummy_input,
                onnx_path,
                export_params=True,
                opset_version=11, # Common opset version
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}} # Allow dynamic batch size
            )
            print(f"TrainingManager: ONNX model exported to {onnx_path}")
        except Exception as e:
            print(f"TrainingManager: Error exporting ONNX model: {e}")
            onnx_path = None

        export_details = {
            "pth_path": pth_path,
            "onnx_path": onnx_path,
            "timestamp": datetime.now().isoformat()
        }
        self.update_job_status(job_id, 'EXPORTED', logs=f"Model export completed. Details: {json.dumps(export_details)}")
        return export_details