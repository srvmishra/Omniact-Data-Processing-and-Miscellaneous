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

def load_omniact_datasets(datapath):
    omniact_datasets = DatasetDict({'train': load_from_disk(os.path.join(datapath, 'train.hf')),
                                    'validation': load_from_disk(os.path.join(datapath, 'val.hf')),
                                    'test': load_from_disk(os.path.join(datapath, 'test.hf'))})
    return omniact_datasets

def filter_by_action_window_length(omniact_datasets):
    for split in omniact_datasets:
        omniact_datasets[split] = omniact_datasets[split].filter(lambda x: x['action_window_length'] > 0)
    return omniact_datasets

def remove_som_prompt(x):
    """
    works only for a single sample
    """
    text2replace = 'For your convinience, I have labeled the candidates with numeric marks and bounding boxes on the screenshot. '

    new_conversations = [
        [
            {
                "role": "system",
                "content": conv[0]['content'].replace('web', 'web and UI')
            },
            {
                "role": "user",
                "content": conv[1]['content'].replace(text2replace, '')
            }
        ]
        for conv in x['conversations']
    ]

    x['conversations'] = new_conversations
    return x

def filter_omniact_datasets(omniact_datasets, filter_condition='desktop_SoM'):
    if filter_condition == 'desktop_SoM':
        for split in omniact_datasets:
            omniact_datasets[split] = omniact_datasets[split].filter(lambda x: x['valid_desktop_annotation_filepath'])
            omniact_datasets[split].remove_columns('image').rename_column('som_images', 'image')
            print(sum([x is not None for x in omniact_datasets[split]['annotated_image']]) == len(omniact_datasets[split]['annotated_image']))
            print(f'{filter_condition} data only; split: {split}; length: {len(omniact_datasets[split])}')
            print('-------------------------------------------------------------------------------------------')
    elif filter_condition == 'desktop':
        condition = lambda x: not x['is_web_data']
        for split in omniact_datasets:
            omniact_datasets[split] = omniact_datasets[split].filter(condition)
            print(sum(['web' not in x for x in omniact_datasets[split]['images_path']]) == len(omniact_datasets[split]['images_path']))
            print(f'{filter_condition} data only; split: {split}; length: {len(omniact_datasets[split])}')
            print('-------------------------------------------------------------------------------------------')
            omniact_datasets[split] = omniact_datasets[split].map(lambda x: remove_som_prompt(x))
    elif filter_condition == 'web':
        condition = lambda x: x['is_web_data']
        for split in omniact_datasets:
            omniact_datasets[split] = omniact_datasets[split].filter(condition)
            print(sum(['web' in x for x in omniact_datasets[split]['images_path']]) == len(omniact_datasets[split]['images_path']))
            print(f'{filter_condition} data only; split: {split}; length: {len(omniact_datasets[split])}')
            print('-------------------------------------------------------------------------------------------')
            omniact_datasets[split] = omniact_datasets[split].map(lambda x: remove_som_prompt(x))
    else:
        print("No filter condition") # does not work for omniact - so leave it, do not use filter, just remove som prompts
        for split in omniact_datasets:
            omniact_datasets[split] = omniact_datasets[split].map(lambda x: remove_som_prompt(x))
    return omniact_datasets

def expand_dataset(dataset):
    def expand(sample):
        return {'image': [sample['images_path']]*sample['action_window_length'],
                'labels': sample['labels'],
                'conversations': sample['conversations']}

    cols_to_keep = ['images_path', 'labels', 'conversations', 'action_window_length']
    cols_to_remove = [col for col in dataset.column_names if col not in cols_to_keep]
    filtered_dataset = dataset.remove_columns(cols_to_remove)

    expanded_dataset = filtered_dataset.map(expand, batched=False)
    expanded_dataset.remove_columns(['action_window_length', 'images_path'])

    expanded_df = expanded_dataset.to_pandas().explode(['image', 'conversations', 'labels'])
    expanded_dataset = Dataset.from_pandas(expanded_df)
    return expanded_dataset

def viz_conversations_and_labels(conversations, labels):
    """
    works only for a batch of samples
    for a single sample, pass conversations and labels wrapped inside a list like
    [conversations], [labels]
    """
    show_format = lambda x: ('\n********************************************************************************\n').join(x)
    final_texts = []
    for sample_convs, sample_labels in zip(conversations, labels):
        sample_texts = []
        for conv, label in zip(sample_convs, sample_labels):
            task_prompt = conv[1]['content']
            sample_texts.append(task_prompt + '\n' + label)
        final_texts.append(('\n\n').join(sample_texts))
    print(show_format(final_texts).strip()) 

def inspect_batch(omniact_datasets, batch_size):
    for split in omniact_datasets:
        batch = omniact_datasets[split].shuffle(42).select(range(batch_size))
        print(f'Printing a batch from {split} split\n')
        print('image paths: \n')
        print(('\n').join(batch['images_path']))
        print('+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
        # print(batch['conversations'])
        viz_conversations_and_labels(batch['conversations'], batch['labels'])
        print('+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
    return

class Sampler(object):
    def __init__(self):
        self.sampler = np.random.RandomState(42)

@dataclass
class OmniactDataCollatorv2(object):
    """Collate examples for supervised fine-tuning. Change the collate function for OS-Atlas, change the processor and 
       the things inside the __call__ function. In OS-Atlas, the process vision info function from qwen utils is resizing the
       images before feeding to the VL model. Our coordinates are not normalized wrt image size, so it will create error
       and undesirable performance after training. So bypass process vision info. Provide direct image, modify prompts and
       use this collator itself. Another reason to do so is - Mind2Web provides images directly instead of paths"""

    processor: MagmaProcessor
    image_dir: "my_dataset_dir/omniact"

    def image_path_fn(self, img_path):
        return os.path.join(self.image_dir, img_path)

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

        # sample from here -- conversations, labels, and only load som images -- 
        # basically filter out the dataset before passing it to the collator
        image_paths, targets, conversations = batch['image'], batch['labels'], batch['conversations']

        images = [Image.open(self.image_path_fn(img_path)).convert("RGB") for img_path in image_paths]
        # print([len(conv) for conv in conversations])
        # print([len(label) for label in targets])
        # print(batch['action_window_length'])
        # print(targets)
        # print(conversations)

        # if we are processing samples without batched mode
        if not isinstance(images, list):
            images = [images]
            conversations = [conversations]
            targets = [targets]
        # print(conversations)
        for image, conversation, target in zip(images, conversations, targets):
            # if action_win > 1:
            #     index = self.sampler.sampler.choice(action_win, size=1).item()
            # elif action_win == 1:
            #     index = 0
            # else:
            #     continue

            # print(conversations[index])
            # print(target[index])
            prompt = self.processor.tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            labels_ = self.processor.tokenizer(target, truncation=True, padding=True, return_tensors='pt')['input_ids']

            # prompt = self.processor.tokenizer.apply_chat_template(conversation[index], tokenize=False, add_generation_prompt=True)
            inputs = self.processor(images=[image], texts=prompt, return_tensors='pt')
            # labels_ = self.processor.tokenizer(target[index], truncation=True, padding=True, return_tensors='pt')['input_ids']

            input_ids.append(inputs['input_ids'].transpose(0, 1))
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
                                                    padding_value=self.processor.tokenizer.pad_token_id).transpose(1, 2)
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
        
        batch = dict(input_ids=input_ids, labels=labels, attention_mask=input_ids.ne(self.processor.tokenizer.pad_token_id),
                     pixel_values=pixel_values_padded, image_sizes=image_sizes_padded)
        return batch

@dataclass
class OmniactDataCollator(object):
    """Collate examples for supervised fine-tuning. Change the collate function for OS-Atlas, change the processor and 
       the things inside the __call__ function. In OS-Atlas, the process vision info function from qwen utils is resizing the
       images before feeding to the VL model. Our coordinates are not normalized wrt image size, so it will create error
       and undesirable performance after training. So bypass process vision info. Provide direct image, modify prompts and
       use this collator itself. Another reason to do so is - Mind2Web provides images directly instead of paths"""

    processor: MagmaProcessor
    sampler: Sampler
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

        # sample from here -- conversations, labels, and only load som images -- 
        # basically filter out the dataset before passing it to the collator
        images, conversations, targets = batch['image'], batch['conversations'], batch['labels']
        # print([len(conv) for conv in conversations])
        # print([len(label) for label in targets])
        # print(batch['action_window_length'])
        # print(targets)
        # print(conversations)

        # if we are processing samples without batched mode
        if not isinstance(images, list):
            images = [images]
            conversations = [conversations]
            targets = [targets]
        # print(conversations)
        for image, conversation, target, action_win in zip(images, conversations, targets, batch['action_window_length']):
            if action_win > 1:
                index = self.sampler.sampler.choice(action_win, size=1).item()
            elif action_win == 1:
                index = 0
            else:
                continue

            # print(conversations[index])
            # print(target[index])
            prompt = self.processor.tokenizer.apply_chat_template(conversation[index], tokenize=False, add_generation_prompt=True)
            labels_ = self.processor.tokenizer(target[index], truncation=True, padding=True, return_tensors='pt')['input_ids']

            # prompt = self.processor.tokenizer.apply_chat_template(conversation[index], tokenize=False, add_generation_prompt=True)
            inputs = self.processor(images=[image], texts=prompt, return_tensors='pt')
            # labels_ = self.processor.tokenizer(target[index], truncation=True, padding=True, return_tensors='pt')['input_ids']

            input_ids.append(inputs['input_ids'].transpose(0, 1))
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
                                                    padding_value=self.processor.tokenizer.pad_token_id).transpose(1, 2)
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
                        pixel_values=pixel_values_padded, image_grid_thw=image_sizes_padded)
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

    DataCollator = OmniactDataCollator(processor=processor, sampler=Sampler(), model_name="magma")

    # actually depends from where you are running
    # if your cwd is data_utils, then use ../my_dataset_dir
    # if your cwd is Customized_Magma, then use my_dataset_dir
    basepath = "my_dataset_dir/omniact" 

    conditions = ['both', 'desktop_SoM', 'desktop', 'web']
    for condition in conditions:
        omniact_datasets = load_omniact_datasets(basepath)
        omniact_datasets = filter_omniact_datasets(omniact_datasets, filter_condition=condition)
        inspect_batch(omniact_datasets, 5)
        print('===========================================================================================')

    omniact_datasets = load_omniact_datasets(basepath)
    print([len(omniact_datasets[split]) for split in omniact_datasets])
    omniact_datasets = filter_by_action_window_length(omniact_datasets)
    print([len(omniact_datasets[split]) for split in omniact_datasets])
    
    batch_sizes = [16, 8, 4, 2]
    for batch_size in batch_sizes:
        for split in omniact_datasets:
            samples = omniact_datasets[split].shuffle(42).select(range(20))
            samples.map(lambda x: DataCollator(x), batched=True, batch_size=batch_size)
