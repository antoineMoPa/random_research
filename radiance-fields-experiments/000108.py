"""Repeat 107 with 10% higher AdamW rates, including both cosine schedule floors."""
from importlib import import_module

if __name__ == '__main__':
    previous = import_module('000105')
    previous.training.main(
        number=108, widths=import_module('000103').WIDTHS,
        steps=7759, text_steps=7750, image_steps=7750,
        dataset=previous.expanded_corpus, lr_scale=1.10 ** 3,
    )
