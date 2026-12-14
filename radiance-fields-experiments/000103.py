"""Widen 102's dense layers at the same training budget and 1,024-value code."""
from importlib import import_module

# Hidden units in the field encoder, feature plane decoder and image encoder.
WIDTHS = (192, 280, 368)

if __name__ == '__main__':
    import_module('000101').main(number=103, widths=WIDTHS, steps=6207,
                                 text_steps=6200, image_steps=6200)
