"""Repeat 106 with 50% more steps in all three stages and the same learning rates."""
from importlib import import_module

if __name__ == '__main__':
    data = import_module('000105')
    # 7,759 × 1.5 rounds up to 11,639 field batches. Stretch both cosine schedules.
    data.training.main(
        number=109, widths=import_module('000103').WIDTHS,
        steps=11639, text_steps=11625, image_steps=11625,
        dataset=data.expanded_corpus, lr_scale=1.10,
    )
