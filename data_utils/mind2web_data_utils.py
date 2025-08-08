import numpy as np
import os
import torch
from PIL import Image
import json
import pickle
import re
from datasets import load_dataset, Dataset, DatasetDict, load_from_disk
from dataclasses import dataclass, field
from magma.processing_magma import MagmaProcessor
import torch
from transformers import AutoModelForCausalLM
from transformers import AutoProcessor 

def load_mind2web_datasets(datapath):
    # data_files = {'train': os.path.join(datapath, 'train.hf'),
    #               'validation': os.path.join(datapath, 'val.hf'),
    #               'test': os.path.join(datapath, 'test.hf')}
    # mind2web_datasets = load_dataset('hf', data_files=data_files, field='data')

    filepath = os.path.join(datapath, "Mind2Web_SoM_magma_formatted.hf")
    mind2web_datasets = load_dataset(filepath)
    return mind2web_datasets

def inspect_batch(mind2web_datasets, batch_size):
    for split in mind2web_datasets:
        batch = mind2web_datasets[split].shuffle(42).select(batch_size)
        print(f'Printing a batch from {split} split\n')
        print('conversations: \n')
        print(('\n\n\n\n').join(batch['conversations']))
        print('+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
        print('labels:\n')
        print(('\n\n\n\n').join(batch['labels']))
        print('+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
    return

@dataclass
class Mind2WebDataCollator(object):
    """Collate examples for supervised fine-tuning. Change the collate function for OS-Atlas, change the processor and 
       the things inside the __call__ function"""

    processor: MagmaProcessor
    model_name: "magma"

    def __call__(self, batch):
        # assumes that batch is a dict with the same keys as in the huggingface dataset, and the values are lists 
        # but when the same dataset is loaded as a pytorch dataset, batch contains a list of dictionaries of individual samples
        # so we write a function to transform it here:
        if isinstance(batch, list):
            batch_keys = batch[0].keys()
            new_batch = {k: None for k in batch_keys}
            for k in batch_keys:
                new_batch[k] = [x[k] for x in batch]
            batch = new_batch
            assert isinstance(batch, dict)

        input_ids, pixel_values, image_sizes, labels = [], [], [], []

        # sample from here -- conversations, labels, and only load som images -- basically filter out the dataset before passing it to the collator
        images, conversations, targets = batch['image'], batch['conversations'], batch['labels']

        # if we are processing samples without batched mode
        if not isinstance(images, list):
            images = [images]
            conversations = [conversations]
            targets = [targets]

        for image, conversation, target in zip(images, conversations, targets):
            prompt = self.processor.tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(images=[image], texts=prompt, return_tensors='pt')
            labels_ = self.processor.tokenizer(target, truncation=True, padding=True, return_tensors='pt')['input_ids']

            input_ids.append(inputs['input_ids'])
            labels.append(labels_.transpose(0, 1))

            pixel_values.append(inputs['pixel_values'])
            image_sizes.append(inputs['image_sizes'])

        # print([x.shape for x in input_ids])
        # print([l.shape for l in labels])
        # print([p.shape for p in pixel_values])
        # print([i.shape for i in image_sizes])
        # input_ids = torch.cat(input_ids, dim=0)
        # labels = torch.cat(labels, dim=0)
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, 
                                                    padding_value=self.processor.tokenizer.pad_token_id)
        # print(input_ids.shape)
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100).transpose(1, 2)
        # print(labels.shape)
        input_ids = input_ids[:, :self.processor.tokenizer.model_max_length]
        labels = labels[:, :self.processor.tokenizer.model_max_length]

        # pixel_values = [torch.cat(pv, dim=0) for pv in pixel_values]
        # image_sizes = [torch.cat(isz, dim=0) for isz in image_sizes]
        pixel_values_padded = torch.nn.utils.rnn.pad_sequence(pixel_values, batch_first=True, padding_value=0)
        image_sizes_padded = torch.nn.utils.rnn.pad_sequence(image_sizes, batch_first=True, padding_value=0)
        # print(pixel_values_padded.shape)
        # print(image_sizes_padded.shape)
        
        if self.model_name == 'os-atlas':
            batch = dict(input_ids=input_ids, labels=labels, attention_mask=input_ids.ne(self.processor.tokenizer.pad_token_id),
                        pixel_values=pixel_values_padded)
        else:
            batch = dict(input_ids=input_ids, labels=labels, attention_mask=input_ids.ne(self.processor.tokenizer.pad_token_id),
                        pixel_values=pixel_values_padded, image_sizes=image_sizes_padded)

        return batch 

if __name__=="__main__":
    dtype = torch.bfloat16
    device = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained("microsoft/Magma-8B", trust_remote_code=True, torch_dtype=dtype)
    processor = AutoProcessor.from_pretrained("microsoft/Magma-8B", trust_remote_code=True)
    model.to(device)

    DataCollator = Mind2WebDataCollator(processor=processor, model_name="magma")

    # actually depends from where you are running
    # if your cwd is data_utils, then use ../my_dataset_dir
    # if your cwd is Customized_Magma, then use my_dataset_dir
    basepath = "my_dataset_dir/"
    mind2web_datasets = load_mind2web_datasets(basepath)
    print(mind2web_datasets)

    batch_sizes = [4, 8, 16]
    for batch_size in batch_sizes:
        for split in mind2web_datasets:
            samples = mind2web_datasets[split].shuffle(42).select(range(20))
            samples.map(lambda x: DataCollator(x), batched=True, batch_size=batch_size)
