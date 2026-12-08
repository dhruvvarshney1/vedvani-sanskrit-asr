import pandas as pd
import numpy as np
from transformers import Wav2Vec2CTCTokenizer
from transformers import Wav2Vec2ForCTC , HubertForCTC
from transformers import Wav2Vec2FeatureExtractor
from transformers import Wav2Vec2Processor
from transformers import TrainingArguments
from transformers import Trainer
import torch
from datasets import Dataset
import librosa
from datasets import load_dataset, load_metric
from torch.utils.data import DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup
from torch.cuda.amp import GradScaler, autocast 
import os
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")  # This will print whether a GPU is being used.

# Save the split DataFrames to CSV files
df_train = pd.read_csv('/home/pggemmaaward/abhinay/home/sujeet-pg/Whole_dataset/train.csv')
df_val= pd.read_csv('/home/pggemmaaward/abhinay/home/sujeet-pg/Whole_dataset/validation.csv')
df_test= pd.read_csv('/home/pggemmaaward/abhinay/home/sujeet-pg/Whole_dataset/test.csv')

df_train['path'] = df_train['path'].str.replace('/home/manoranjan/manoranjan/work3/', '/home/pggemmaaward/abhinay/home/sujeet-pg/')
df_val['path'] = df_val['path'].str.replace('/home/manoranjan/manoranjan/work3/', '/home/pggemmaaward/abhinay/home/sujeet-pg/')
df_test['path'] = df_test['path'].str.replace('/home/manoranjan/manoranjan/work3/', '/home/pggemmaaward/abhinay/home/sujeet-pg/')

df_train = df_train[df_train['length'] < 30]
df_val = df_val[df_val['length'] < 30]
df_test = df_test[df_test['length'] < 30]

train_data = Dataset.from_pandas(df_train)
test_data = Dataset.from_pandas(df_val)

tokenizer = Wav2Vec2CTCTokenizer("/home/pggemmaaward/abhinay/home/sujeet-pg/vocab.json", unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=True)
processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

processor.save_pretrained("/home/pggemmaaward/checkpoints/wav2vec2_processor")

def speech_file_to_array_fn(batch):
    speech_array, sampling_rate = librosa.load(batch["path"], sr=16000)
    batch["speech"] = speech_array
    batch["sampling_rate"] = sampling_rate
    batch["target_text"] = batch["text"]
    return batch

test_data = test_data.map(speech_file_to_array_fn, remove_columns=test_data.column_names)
train_data = train_data.map(speech_file_to_array_fn, remove_columns=train_data.column_names)

def prepare_dataset(batch):
    # check that all files have the correct sampling rate

    batch["input_values"] = processor(batch["speech"], sampling_rate=batch["sampling_rate"][0]).input_values

    with processor.as_target_processor():
        batch["labels"] = processor(batch["target_text"]).input_ids
    return batch

train_data = train_data.map(prepare_dataset, remove_columns=train_data.column_names, batch_size=32, batched=True)
test_data = test_data.map(prepare_dataset, remove_columns=test_data.column_names, batch_size=32,  batched=True)

import torch

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

@dataclass
class DataCollatorCTCWithPadding:
    """
    Data collator that will dynamically pad the inputs received.
    Args:
        processor (:class:`~transformers.Wav2Vec2Processor`)
            The processor used for proccessing the data.
        padding (:obj:`bool`, :obj:`str` or :class:`~transformers.tokenization_utils_base.PaddingStrategy`, `optional`, defaults to :obj:`True`):
            Select a strategy to pad the returned sequences (according to the model's padding side and padding index)
            among:
            * :obj:`True` or :obj:`'longest'`: Pad to the longest sequence in the batch (or no padding if only a single
              sequence if provided).
            * :obj:`'max_length'`: Pad to a maximum length specified with the argument :obj:`max_length` or to the
              maximum acceptable input length for the model if that argument is not provided.
            * :obj:`False` or :obj:`'do_not_pad'` (default): No padding (i.e., can output a batch with sequences of
              different lengths).
    """

    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different lenghts and need
        # different padding methods
        input_features = [{"input_values": feature["input_values"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        batch = self.processor.pad(
            input_features,
            padding=self.padding,
            return_tensors="pt",
        )

        labels_batch = self.processor.pad(
            labels=label_features,
            padding=self.padding,
            return_tensors="pt",
        )

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        batch["labels"] = labels

        return batch

data_collator = DataCollatorCTCWithPadding(processor=processor, padding=True)

wer_metric = load_metric("wer" , trust_remote_code=True)
cer_metric = load_metric("cer" , trust_remote_code=True)

def compute_metrics(outputs , labels):
  logits = outputs.logits
  predictions = torch.argmax(logits, dim=-1)
  labels[labels == -100] = processor.tokenizer.pad_token_id
  pred_str = processor.batch_decode(predictions)
  label_str = processor.batch_decode(labels, group_tokens=False)
  wer = wer_metric.compute(predictions=pred_str, references=label_str)
  cer = cer_metric.compute(predictions=pred_str, references=label_str)
  return wer , cer


cache_dir = "/home/pggemmaaward/abhinay/cache"

model = HubertForCTC.from_pretrained(
    "Abhinay123/hubert_t",
    cache_dir = cache_dir,
    attention_dropout=0.1,
    hidden_dropout=0.1,
    feat_proj_dropout=0.0,
    mask_time_prob=0.05,
    layerdrop=0.1,
    ctc_loss_reduction="mean",
    pad_token_id=processor.tokenizer.pad_token_id,
    vocab_size=len(processor.tokenizer),
    ignore_mismatched_sizes=True,
)

#model.init_adapter_layers()
model.gradient_checkpointing_enable()
model.freeze_feature_extractor()

if torch.cuda.is_available():
    model.cuda()

#model.freeze_base_model()
# adapter_weights = model._get_adapters()
# for param in adapter_weights.values():
#     param.requires_grad = True

# Training loop parameters
output_dir = "/home/pggemmaaward/checkpoints/hubert_lr_1e5"
group_by_length = True
per_device_train_batch_size = 12
per_device_eval_batch_size = 4
gradient_accumulation_steps = 2
evaluation_strategy = "steps"
num_train_epochs = 30
fp16 = torch.cuda.is_available()
save_steps = 1400
eval_steps = 1400
logging_steps = 1400
learning_rate = 1e-5
warmup_steps = 1500
save_total_limit = 1
cuda = 100
save = 0

# Define train_loader and test_loader
train_loader = DataLoader(train_data, batch_size=per_device_train_batch_size,collate_fn=data_collator)
test_loader = DataLoader(test_data, batch_size=per_device_eval_batch_size,collate_fn=data_collator)

# Training loop
optimizer = AdamW(model.parameters(), lr=learning_rate)
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_train_epochs*len(train_loader))

scaler = GradScaler()  # Gradient scaler for FP16 training

# Open the file in write mode
file_path = "/home/pggemmaaward/checkpoints/hubert_lr_1e5/epoch_info.txt"
with open(file_path, "w") as file:

    for epoch in range(num_train_epochs):
        model.train()

        for step, batch in enumerate(tqdm(train_loader, desc=f"Training Epoch {epoch}")):
            inputs = {k: v.to(device) for k, v in batch.items()}

            with autocast():  # Use autocast for FP16
                
                outputs = model(**inputs)
                loss = outputs.loss

            scaler.scale(loss).backward()  # Scale the loss value
            if (step + 1) % gradient_accumulation_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            if (step + 1) % logging_steps == 0:
                print(f"Epoch {epoch}, Step {step}: Loss {loss.item()}")

            if (step + 1) % cuda == 0:
                torch.cuda.empty_cache()
            
        model.eval()
        eval_loss = 0.0
        wer = 0.0
        cer = 0.0
        for eval_batch in test_loader:
            with torch.no_grad():
                eval_inputs = {k: v.to(device) for k, v in eval_batch.items()}
                eval_outputs = model(**eval_inputs)
                wer_t , cer_t = compute_metrics(eval_outputs , eval_inputs["labels"])
                wer += wer_t
                cer += cer_t
                eval_loss += eval_outputs.loss.item()
        eval_loss /= len(test_loader)
        wer /= len(test_loader)
        cer /= len(test_loader)
        print(f"Epoch {epoch},  Eval Loss {eval_loss}, wer {wer}, cer {cer}")
        file.write(f"Epoch {epoch},  Eval Loss {eval_loss}, wer {wer}, cer {cer}\n")
        torch.cuda.empty_cache()
        model.train()

                # if output_dir is not None:
                #     model.save_pretrained(output_dir)
        model_save_dir = os.path.join(output_dir, f"epoch_{epoch}")
        if not os.path.exists(model_save_dir):
            os.makedirs(model_save_dir)
        model.save_pretrained(model_save_dir)

        # Save model
    # model_name = f"wav2vec2_vedas_epoch_final"
    # model.push_to_hub(model_name)
