import pandas as pd
import numpy as np
from transformers import Wav2Vec2CTCTokenizer
from transformers import Wav2Vec2ForCTC
from transformers import Wav2Vec2FeatureExtractor
from transformers import Wav2Vec2Processor
from transformers import TrainingArguments
from transformers import Trainer
import torch
from datasets import Dataset
import librosa
from evaluate import load as load_metric
from torch.utils.data import DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup
from torch.cuda.amp import GradScaler, autocast
import os
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")  # This will print whether a GPU is being used.

# Save the split DataFrames to CSV files
df_train = pd.read_csv('/home/rs/21CS91R11/dhruv/Whole_dataset/svara-train.csv')
df_val= pd.read_csv('/home/rs/21CS91R11/dhruv/Whole_dataset/svara-validation.csv')
df_test= pd.read_csv('/home/rs/21CS91R11/dhruv/Whole_dataset/svara-test.csv')

common_columns = ["path", "text", "length"]  # Adjust names as needed
df_train.columns = common_columns
df_val.columns = common_columns
df_test.columns = common_columns

df_test = df_test[df_test['length'] < 30]
train_data = Dataset.from_pandas(df_train)
test_data = Dataset.from_pandas(df_test)


tokenizer = Wav2Vec2CTCTokenizer("/home/rs/21CS91R11/dhruv/Whole_dataset/vocab.json", unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")

feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=True)
processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

processor = Wav2Vec2Processor.from_pretrained("theainerd/Wav2Vec2-large-xlsr-hindi")

processor.save_pretrained("theainerd/Wav2Vec2-large-xlsr-hindi")

def speech_file_to_array_fn(batch):
    speech_array, sampling_rate = librosa.load(batch["path"], sr=16000)
    batch["speech"] = speech_array
    batch["sampling_rate"] = sampling_rate
    batch["target_text"] = batch["text"]
    return batch

test_data = test_data.map(speech_file_to_array_fn, remove_columns=test_data.column_names)

def prepare_dataset(batch):
    # check that all files have the correct sampling rate

    batch["input_values"] = processor(batch["speech"], sampling_rate=batch["sampling_rate"][0]).input_values

    with processor.as_target_processor():
        batch["labels"] = processor(batch["target_text"]).input_ids
    return batch


test_dataset = test_data.map(prepare_dataset, remove_columns=test_data.column_names, batch_size=32,  batched=True)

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

wer_metric = load_metric("wer")
cer_metric = load_metric("cer")

# Create an empty DataFrame to store results
results_df = pd.DataFrame(columns=["Original String", "Predicted String", "WER", "CER"])


def compute_metrics(outputs, labels):
    global results_df  # Access the global DataFrame
    
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=-1)
    labels[labels == -100] = processor.tokenizer.pad_token_id
    pred_str = processor.batch_decode(predictions)
    label_str = processor.batch_decode(labels, group_tokens=False)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    cer = cer_metric.compute(predictions=pred_str, references=label_str)
    
    # Create a DataFrame to store results for this batch
    batch_results_df = pd.DataFrame({
        "Original String": label_str,
        "Predicted String": pred_str,
        "WER": wer,
        "CER": cer
    })
    
    # Append batch results to the global DataFrame
    results_df = pd.concat([results_df, batch_results_df], ignore_index=True)
    
    return wer, cer

# Function to save results to a CSV file
def save_results_to_csv(filename="metrics_results.csv"):
    global results_df
    results_df.to_csv(filename,index=False)
    print("saved successfully :)")

dir = "/home/rs/21CS91R11/dhruv/Whole_dataset"

model = Wav2Vec2ForCTC.from_pretrained(
    dir
).to(device)

per_device_eval_batch_size = 1
test_loader = DataLoader(test_dataset, batch_size=per_device_eval_batch_size,collate_fn=data_collator)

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
print(f"wer {wer}, cer {cer}")

# Add a summary row to the results DataFrame
summary_row = pd.DataFrame({
    "Original String": ["Average"],
    "Predicted String": [""],
    "WER": [wer],
    "CER": [cer]
})

results_df = pd.concat([results_df, summary_row], ignore_index=True)

# Save results to a CSV file
save_results_to_csv(filename="/home/rs/21CS91R11/dhruv/Whole_dataset/inference.csv")

print(f"wer {wer}, cer {cer}")

