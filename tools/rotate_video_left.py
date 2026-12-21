"""Rotate a video 90 degrees counterclockwise, preserving AAC audio packets.

Usage: python tools/rotate_video_left.py input.mp4 output.mp4
Requires av and numpy; uses CPU libx264. Refuses to overwrite the output.
"""
import argparse
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


def rotate(source, destination, crf=18):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with av.open(str(source)) as incoming:
        video = incoming.streams.video[0]
        with av.open(str(destination), "w", options={"movflags": "+faststart"}) as outgoing:
            encoded = outgoing.add_stream("libx264", rate=Fraction(30, 1))
            encoded.width, encoded.height = video.height, video.width
            encoded.pix_fmt = "yuv420p"
            encoded.time_base = video.time_base
            encoded.codec_context.time_base = video.time_base
            encoded.options = {"crf": str(crf), "preset": "medium"}
            audio = {stream.index: outgoing.add_stream_from_template(stream)
                     for stream in incoming.streams.audio}
            for packet in incoming.demux():
                if packet.stream.index == video.index:
                    for frame in packet.decode():
                        pixels = np.ascontiguousarray(np.rot90(frame.to_ndarray(format="rgb24")))
                        rotated = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                        rotated.pts, rotated.time_base = frame.pts, frame.time_base
                        for item in encoded.encode(rotated):
                            outgoing.mux(item)
                        count += 1
                elif packet.stream.index in audio and packet.dts is not None:
                    packet.stream = audio[packet.stream.index]
                    outgoing.mux(packet)
            for packet in encoded.encode():
                outgoing.mux(packet)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--crf", type=int, default=18, choices=range(0, 52),
                        metavar="0..51", help="H.264 quality; higher values make smaller files")
    args = parser.parse_args()
    print(f"Rotated {rotate(args.source, args.destination, args.crf)} frames left: {args.destination}")
