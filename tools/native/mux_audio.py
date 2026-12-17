# SPDX-License-Identifier: GPL-3.0-only
"""Copy a full-length render and the first audio track from a synchronized source."""
import argparse
from heapq import merge
from pathlib import Path
import av


def packets(container, stream, origin):
    for packet in container.demux(stream):
        if packet.dts is None:
            if packet.size:
                raise ValueError("Missing decode timestamp")
            continue
        delta = round(origin / packet.time_base)
        packet.dts -= delta
        if packet.pts is not None:
            packet.pts -= delta
        yield packet


def mux(render, original, out):
    if out.suffix.lower() != ".mkv" or out.exists():
        raise ValueError("Use a new .mkv file")
    with render.open("rb") as v, original.open("rb") as a, av.open(v) as video, av.open(a) as source:
        if not video.streams.video or not source.streams.audio or not source.streams.video:
            raise ValueError("Expected a video render and a source video with sound")
        picture, audio, reference = video.streams.video[0], source.streams.audio[0], source.streams.video[0]
        def start(stream):
            return (stream.start_time or 0) * stream.time_base
        def duration(stream, container):
            if stream.duration is not None:
                return float(stream.duration * stream.time_base)
            if container.duration is None:
                raise ValueError("Unknown video duration")
            return container.duration / av.time_base
        if abs(duration(picture, video) - duration(reference, source)) > .08:
            raise ValueError("Use the same full timeline for the render and the source")
        handle = out.open("xb")
        try:
            with handle, av.open(handle, mode="w", format="matroska") as dest:
                streams = {"video": dest.add_stream_from_template(picture),
                           "audio": dest.add_stream_from_template(audio)}
                queues = packets(video, picture, start(picture)), packets(source, audio, start(reference))
                counts = dict.fromkeys(streams, 0)
                for packet in merge(*queues, key=lambda p: p.dts * p.time_base):
                    kind = packet.stream.type
                    counts[kind] += 1
                    packet.stream = streams[kind]
                    dest.mux(packet)
                if not all(counts.values()):
                    raise ValueError("Empty stream")
            return counts
        except BaseException:
            out.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(mux(args.render, args.source, args.output))
