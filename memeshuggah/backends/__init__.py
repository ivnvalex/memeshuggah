"""Text-to-audio backend.

    load(service_url, adapter=None, device=None, dtype=None) -> backend object
    backend.generate(texts, seconds, guidance_scale, seed, **kw) -> torch.Tensor (B, C, T) float32
    backend.sample_rate -> int

ace_music.py    ACE Music V1 Flash (48 kHz stereo songs that sing the meme, through the local acemusic service)
"""
