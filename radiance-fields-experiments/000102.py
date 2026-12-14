"""Repeat 101 with nine complete passes over the same 4,096 training objects.

000101.py contains the shared layers, losses and optimizer steps. Keep its seed,
1,024-value latent, batch size of six and both 6,200-step auxiliary schedules.
"""
from importlib import import_module

if __name__ == '__main__':
    import_module('000101').main(number=102, steps=6207)  # 4,138 entries × 9 / 6 = 6,207
