"""Decode the Opus microphone audio of ESPHome voice satellites."""

import av

_SAMPLE_RATE = 16000
_SAMPLE_WIDTH = 2


class OpusDecoder:
    """Decode one run's Opus packets to 16 kHz 16-bit mono PCM."""

    def __init__(self) -> None:
        """Initialize the decoder."""
        self._codec = av.CodecContext.create("opus", "r")
        self._codec.layout = "mono"
        # Opus always decodes at 48 kHz
        self._codec.sample_rate = 48000
        self._resampler = av.AudioResampler(
            format="s16", layout="mono", rate=_SAMPLE_RATE
        )

    def decode(self, packet: bytes) -> bytes:
        """Decode one packet. A damaged packet gives no audio."""
        try:
            frames = self._codec.decode(av.Packet(packet))
        except av.FFmpegError:
            return b""

        return b"".join(
            bytes(resampled.planes[0])[: resampled.samples * _SAMPLE_WIDTH]
            for frame in frames
            for resampled in self._resampler.resample(frame)
        )
