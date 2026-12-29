from __future__ import annotations

import wave

from wyoming_easy_tts.audio import WavAudioStore


def test_wav_store_round_trip(tmp_path):
    store = WavAudioStore(tmp_path)
    filename = store.save(b"pcm", "abc", rate=22050, width=2, channels=1)

    assert filename == "abc.wav"
    with wave.open(str(tmp_path / filename), "rb") as wav:
        assert wav.getframerate() == 22050
        assert wav.getsampwidth() == 2
        assert wav.getnchannels() == 1
        assert wav.readframes(1) == b"pc"
    assert store.read(filename) == (tmp_path / filename).read_bytes()
    store.delete(filename)
    assert not (tmp_path / filename).exists()
