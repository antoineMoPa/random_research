"""Scale each component of 109 to approximately 1.5× its parameter count."""
from importlib import import_module

if __name__ == '__main__':
    data = import_module('000105')
    # Field encoder, plane decoder and image encoder. Attention grows quadratically.
    data.training.main(
        number=110, widths=(288, 420, 552), text_width=208, rgba_width=36,
        steps=11639, text_steps=11625, image_steps=11625,
        dataset=data.expanded_corpus, lr_scale=1.10,
    )
