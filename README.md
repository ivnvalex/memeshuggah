# memeshuggah

Type a meme, get a short djent-flavoured audio clip.

Demo, 20 s: "No God! Please No! Noooooooo!"

<audio controls src="docs/demo/no-god-please-no.wav"></audio>

[no-god-please-no.wav](docs/demo/no-god-please-no.wav)

The meme is sung over a djent arrangement: down-tuned palm-muted chugs, a steady drum backbone, harsh shouted
vocals. Generation runs locally through [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
by [ACE Music](https://acemusic.ai), with the custom trained [memeshuggah LoRA adapter](https://huggingface.co/ivnvalex/memeshuggah). Output is 48 kHz stereo.
Tested on Apple silicon.

```
"No God! Please No! Noooooooo!"
        │  caption: djent description    lyrics: the meme
        ▼
   Flash language model + LoRA adapter ──► DiT ──► decoder ──► 20 s wav
```

## Quick start

```bash
bash scripts/quickstart.sh
conda activate memeshuggah
make memeshuggah
python -m memeshuggah.cli generate "No God! Please No! Noooooooo!"
```

`python app.py` opens the Gradio UI, and `make stop` stops the service.

## License

ACE Music V1 Flash weights are under the [ACE Music v1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)
(TimeDomain, Inc.). The `acemusic` program is Apache 2.0. The adapter is a derivative of those weights and stays
under the same license. A shared app must show "ACE Music" linked to https://acemusic.ai, and the Gradio header does.

memeshuggah is an independent hobby project. The name is a pun, the project is not affiliated with, endorsed
by or connected to the band Meshuggah.
