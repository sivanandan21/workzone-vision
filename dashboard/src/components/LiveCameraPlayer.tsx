import { useEffect, useRef, useState } from 'react';
import { getStreamMjpegUrl, getStreamSnapshotUrl, getStreamWsUrl } from '../api/client';

interface LiveCameraPlayerProps {
  camId: 'cam_1' | 'cam_2';
  alt: string;
  liveFeed: boolean;
  streamVersion: number;
  fmp4Ready?: boolean;
}

function extractH264MimeCodec(initBytes: Uint8Array): string {
  // Scan moov for 'avcC' box (bytes: [size][avcC][ver][profile][compat][level])
  for (let i = 0; i + 8 < initBytes.length; i += 1) {
    if (
      initBytes[i] === 0x61 &&
      initBytes[i + 1] === 0x76 &&
      initBytes[i + 2] === 0x63 &&
      initBytes[i + 3] === 0x43
    ) {
      const p = initBytes[i + 5].toString(16).padStart(2, '0');
      const c = initBytes[i + 6].toString(16).padStart(2, '0');
      const l = initBytes[i + 7].toString(16).padStart(2, '0');
      return `video/mp4; codecs="avc1.${p}${c}${l}"`;
    }
  }
  return 'video/mp4; codecs="avc1.42c020"';
}

export function LiveCameraPlayer({
  camId,
  alt,
  liveFeed,
  streamVersion,
  fmp4Ready = false,
}: LiveCameraPlayerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [videoReady, setVideoReady] = useState(false);

  const imgSrc = liveFeed
    ? `${getStreamMjpegUrl(camId)}?v=${streamVersion}`
    : `${getStreamSnapshotUrl(camId)}?v=${streamVersion}`;

  useEffect(() => {
    const canMse =
      liveFeed &&
      fmp4Ready &&
      typeof window !== 'undefined' &&
      typeof MediaSource !== 'undefined' &&
      typeof WebSocket !== 'undefined';

    if (!canMse) {
      setVideoReady(false);
      return;
    }

    let cancelled = false;
    let objectUrl: string | null = null;
    let ws: WebSocket | null = null;
    let mediaSource: MediaSource | null = null;
    let sourceBuffer: SourceBuffer | null = null;
    let activeMime: string | null = null;
    let seenInit = false;
    let seenKeyframe = false;
    let queue: Uint8Array[] = [];
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let catchupTimer: ReturnType<typeof setInterval> | null = null;

    const cleanupMse = () => {
      queue = [];
      seenInit = false;
      seenKeyframe = false;
      sourceBuffer = null;
      activeMime = null;
      if (videoRef.current) {
        videoRef.current.removeAttribute('src');
        videoRef.current.load();
      }
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
        objectUrl = null;
      }
      mediaSource = null;
    };

    const pumpQueue = () => {
      const video = videoRef.current;
      if (!video || !sourceBuffer || sourceBuffer.updating) return;

      // Keep memory bounded while keeping smooth live buffer
      if (sourceBuffer.buffered.length > 0 && video.currentTime > 4.0) {
        const start = sourceBuffer.buffered.start(0);
        const trimTo = video.currentTime - 2.0;
        if (trimTo - start > 4.0) {
          try {
            sourceBuffer.remove(start, trimTo);
            return;
          } catch {
            // Continue appending if trim window overlaps active frame
          }
        }
      }

      if (queue.length > 0) {
        const nextChunk = queue.shift();
        if (nextChunk) {
          try {
            const copy = new Uint8Array(nextChunk.byteLength);
            copy.set(nextChunk);
            sourceBuffer.appendBuffer(copy.buffer);
          } catch {
            queue = [];
            setVideoReady(false);
            cleanupMse();
          }
        }
      }
    };

    const initMediaSource = (initBytes: Uint8Array) => {
      const mime = extractH264MimeCodec(initBytes);
      if (!MediaSource.isTypeSupported(mime)) {
        setVideoReady(false);
        return;
      }
      cleanupMse();
      activeMime = mime;
      mediaSource = new MediaSource();
      objectUrl = URL.createObjectURL(mediaSource);
      const video = videoRef.current;
      if (!video) return;
      video.src = objectUrl;

      mediaSource.addEventListener('sourceopen', () => {
        if (cancelled || !mediaSource || mediaSource.readyState !== 'open' || !activeMime) return;
        try {
          sourceBuffer = mediaSource.addSourceBuffer(activeMime);
          sourceBuffer.mode = 'sequence';
          sourceBuffer.addEventListener('updateend', () => {
            if (cancelled || !videoRef.current || !sourceBuffer) return;
            const v = videoRef.current;
            if (sourceBuffer.buffered.length > 0) {
              const end = sourceBuffer.buffered.end(sourceBuffer.buffered.length - 1);
              const lag = end - v.currentTime;
              if (lag > 0.65) {
                v.currentTime = Math.max(0, end - 0.16);
                v.playbackRate = 1.0;
              } else if (lag > 0.30) {
                v.playbackRate = 1.2;
              } else if (v.playbackRate !== 1.0) {
                v.playbackRate = 1.0;
              }
            }
            if (v.paused) {
              v.play().catch(() => {});
            }
            pumpQueue();
          });
          queue.unshift(initBytes);
          seenInit = true;
          pumpQueue();
        } catch {
          setVideoReady(false);
          cleanupMse();
        }
      });
    };

    const connectWs = () => {
      if (cancelled) return;
      try {
        ws = new WebSocket(getStreamWsUrl(camId));
        ws.binaryType = 'arraybuffer';
      } catch {
        setVideoReady(false);
        return;
      }

      ws.onmessage = (ev: MessageEvent) => {
        if (cancelled || !(ev.data instanceof ArrayBuffer)) return;
        const view = new Uint8Array(ev.data);
        if (view.byteLength < 2) return;
        const kind = view[0];
        const payload = view.subarray(1);

        if (kind === 1) {
          seenKeyframe = false;
          initMediaSource(new Uint8Array(payload));
          return;
        }
        if (!seenInit) return;
        if (kind === 2) {
          seenKeyframe = true;
        } else if (!seenKeyframe) {
          return;
        }
        if (queue.length > 15) {
          // Drop queued fragments if browser paused and wait cleanly for next keyframe
          queue = [];
          seenKeyframe = false;
          return;
        }
        queue.push(new Uint8Array(payload));
        pumpQueue();
      };

      ws.onclose = () => {
        if (!cancelled) {
          setVideoReady(false);
          reconnectTimer = setTimeout(connectWs, 1500);
        }
      };
      ws.onerror = () => {
        ws?.close();
      };
    };

    connectWs();
    catchupTimer = setInterval(() => {
      const v = videoRef.current;
      if (cancelled || !v || !sourceBuffer || sourceBuffer.updating) return;
      if (sourceBuffer.buffered.length > 0) {
        const end = sourceBuffer.buffered.end(sourceBuffer.buffered.length - 1);
        if (end - v.currentTime > 0.9) {
          v.currentTime = Math.max(0, end - 0.16);
          v.playbackRate = 1.0;
          if (v.paused) {
            v.play().catch(() => {});
          }
        }
      }
    }, 1000);

    return () => {
      cancelled = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      if (catchupTimer) clearInterval(catchupTimer);
      if (ws) {
        try {
          ws.close();
        } catch {
          // Ignore close errors
        }
      }
      setVideoReady(false);
      cleanupMse();
    };
  }, [camId, liveFeed, fmp4Ready, streamVersion]);

  return (
    <>
      <video
        ref={videoRef}
        autoPlay
        muted
        playsInline
        onPlaying={() => setVideoReady(true)}
        onLoadedData={() => setVideoReady(true)}
        className={videoReady ? 'h-full w-full object-contain' : 'hidden'}
      />
      <img
        src={imgSrc}
        alt={alt}
        className={videoReady ? 'hidden' : 'h-full w-full object-contain'}
      />
    </>
  );
}
