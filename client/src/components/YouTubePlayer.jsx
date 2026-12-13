import { forwardRef, useEffect, useImperativeHandle, useRef } from 'react';

// Load YouTube's IFrame Player API script once for the whole app.
let apiReady = null;
function loadYouTubeApi() {
  if (!apiReady) {
    apiReady = new Promise((resolve) => {
      if (window.YT?.Player) return resolve(window.YT);
      window.onYouTubeIframeAPIReady = () => resolve(window.YT);
      const script = document.createElement('script');
      script.src = 'https://www.youtube.com/iframe_api';
      document.body.appendChild(script);
    });
  }
  return apiReady;
}

// The video's length in seconds, read from a hidden player. null if YouTube doesn't answer.
export async function getVideoDuration(url) {
  const id = url.match(/(?:v=|youtu\.be\/|shorts\/|embed\/|live\/)([\w-]{11})/)?.[1];
  if (!id) return null;
  const box = document.createElement('div');
  box.style.cssText = 'position:absolute;left:-9999px';
  box.appendChild(document.createElement('div'));
  document.body.appendChild(box);
  let player;
  const seconds = await Promise.race([
    loadYouTubeApi().then((YT) => new Promise((resolve) => {
      player = new YT.Player(box.firstChild, {
        videoId: id,
        events: { onReady: (e) => resolve(e.target.getDuration() || null), onError: () => resolve(null) },
      });
    })),
    new Promise((resolve) => setTimeout(resolve, 8000, null)),
  ]);
  player?.destroy?.();
  box.remove();
  return seconds;
}

/**
 * Embedded YouTube player. The parent gets a ref with seekTo(seconds),
 * and onTime(seconds) is called about twice a second while it plays.
 */
const YouTubePlayer = forwardRef(function YouTubePlayer({ videoId, onTime }, ref) {
  const holder = useRef(null);
  const player = useRef(null);
  const pending = useRef(null); // a seek requested before the player was ready

  useImperativeHandle(ref, () => ({
    seekTo(seconds) {
      if (player.current?.seekTo) {
        player.current.seekTo(seconds, true);
        player.current.playVideo();
      } else {
        pending.current = seconds;
      }
    },
  }));

  useEffect(() => {
    let cancelled = false;
    let timer;

    loadYouTubeApi().then((YT) => {
      if (cancelled) return;
      player.current = new YT.Player(holder.current, {
        videoId,
        playerVars: { rel: 0, modestbranding: 1 },
        events: {
          onReady: () => {
            if (pending.current != null) {
              player.current.seekTo(pending.current, true);
              pending.current = null;
            }
          },
        },
      });
      timer = setInterval(() => {
        const t = player.current?.getCurrentTime?.();
        if (typeof t === 'number') onTime?.(t);
      }, 500);
    });

    return () => {
      cancelled = true;
      clearInterval(timer);
      player.current?.destroy?.();
      player.current = null;
    };
  }, [videoId]);

  return (
    <div className="aspect-video w-full overflow-hidden rounded-xl bg-black">
      <div ref={holder} className="h-full w-full" />
    </div>
  );
});

export default YouTubePlayer;
