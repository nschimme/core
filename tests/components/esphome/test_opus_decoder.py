"""Test decoding the Opus microphone audio of ESPHome voice satellites."""

import numpy as np

from homeassistant.components.esphome.opus_decoder import OpusDecoder

from .common import encode_opus


def test_decode() -> None:
    """Test a tone keeps its length, pitch and level."""
    samples = np.arange(16000)
    tone = (8000 * np.sin(2 * np.pi * 440 * samples / 16000)).astype(np.int16)
    decoder = OpusDecoder()

    pcm = b"".join(decoder.decode(packet) for packet in encode_opus(tone.tobytes()))

    decoded = np.frombuffer(pcm, dtype=np.int16)
    # The resampler may keep up to a packet back
    assert len(tone) - 320 <= len(decoded) <= len(tone) + 320
    middle = decoded[4000:12000].astype(float)
    spectrum = np.abs(np.fft.rfft(middle * np.hanning(len(middle))))
    assert abs(np.argmax(spectrum) * 16000 / len(middle) - 440) <= 2
    assert abs(np.sqrt(np.mean(middle**2)) - 8000 / np.sqrt(2)) < 500


def test_damaged_packet_gives_no_audio() -> None:
    """Test decoding goes on after a damaged packet."""
    decoder = OpusDecoder()
    packets = encode_opus(bytes(6400))

    assert decoder.decode(packets[0])
    # Code 3 packet whose frame count byte is missing
    assert decoder.decode(b"\xbb") == b""
    assert decoder.decode(packets[1])
