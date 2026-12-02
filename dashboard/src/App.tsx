import { useCallback, useEffect, useRef, useState } from 'react';
import { FileText, Maximize2, Minimize2, RefreshCw, Shield } from 'lucide-react';
import {
  downloadReport,
  fetchStreamStatus,
  type ReportExportOptions,
  type StreamStatusResponse,
} from './api/client';
import { LiveCameraPlayer } from './components/LiveCameraPlayer';
import { ReportDownloadModal } from './components/ReportDownloadModal';
import type { AuthSession } from './types/workzone';

const DEFAULT_SESSION: AuthSession = {
  username: 'authority@workzone.local',
  role: 'Authorities',
};

const CAMERA_CARDS: ReadonlyArray<{ id: 'cam_1' | 'cam_2'; label: string; title: string }> = [
  { id: 'cam_1', label: 'Camera 1', title: 'Camera 1 (Room 1 Main Entry/Exit)' },
  { id: 'cam_2', label: 'Camera 2', title: 'Camera 2 (Room 2 Connecting Door)' },
];

export function App() {
  const [liveFeed, setLiveFeed] = useState<boolean>(true);
  const [streamVersion, setStreamVersion] = useState<number>(() => Date.now());
  const [exporting, setExporting] = useState<boolean>(false);
  const [reportModalOpen, setReportModalOpen] = useState<boolean>(false);
  const [reportError, setReportError] = useState<string | null>(null);
  const [fullscreenCam, setFullscreenCam] = useState<'cam_1' | 'cam_2' | null>(null);
  const [nowDate, setNowDate] = useState<Date>(() => new Date());

  useEffect(() => {
    const clockTimer = setInterval(() => setNowDate(new Date()), 1000);
    return () => clearInterval(clockTimer);
  }, []);

  const formattedNow = nowDate.toLocaleString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: true,
  });
  const camRefs = useRef<Record<'cam_1' | 'cam_2', HTMLDivElement | null>>({
    cam_1: null,
    cam_2: null,
  });
  const [streamStatus, setStreamStatus] = useState<StreamStatusResponse>({
    cam_1: { live: false, frames_received: 0, last_frame_age_sec: null },
    cam_2: { live: false, frames_received: 0, last_frame_age_sec: null },
  });

  useEffect(() => {
    const onFullscreenChange = () => {
      if (!document.fullscreenElement) {
        setFullscreenCam(null);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setFullscreenCam(null);
      }
    };
    document.addEventListener('fullscreenchange', onFullscreenChange);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('fullscreenchange', onFullscreenChange);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  const toggleFullscreen = useCallback(
    async (camId: 'cam_1' | 'cam_2') => {
      if (fullscreenCam === camId) {
        setFullscreenCam(null);
        if (document.fullscreenElement && document.exitFullscreen) {
          try {
            await document.exitFullscreen();
          } catch {
            // Ignore exit errors in embedded environments
          }
        }
        return;
      }
      setFullscreenCam(camId);
      const container = camRefs.current[camId];
      if (container && typeof container.requestFullscreen === 'function') {
        try {
          await container.requestFullscreen();
        } catch {
          // CSS fixed full-viewport overlay remains active as clean fallback
        }
      }
    },
    [fullscreenCam],
  );

  const pollStatus = useCallback(async () => {
    try {
      const status = await fetchStreamStatus();
      setStreamStatus(status);
    } catch {
      // Preserve last known status if offline
    }
  }, []);

  useEffect(() => {
    void pollStatus();
    const timer = setInterval(() => void pollStatus(), 3000);
    return () => clearInterval(timer);
  }, [pollStatus]);

  const handleDownloadReport = async (options: ReportExportOptions) => {
    setExporting(true);
    setReportError(null);
    try {
      const { blob, filename } = await downloadReport(DEFAULT_SESSION, options);
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = filename;
      link.click();
      URL.revokeObjectURL(url);
      setReportModalOpen(false);
    } catch (err) {
      setReportError(err instanceof Error ? err.message : 'Unable to download report.');
    } finally {
      setExporting(false);
    }
  };

  const handleRefresh = () => {
    setStreamVersion(Date.now());
    void pollStatus();
  };

  const renderBadge = (camId: 'cam_1' | 'cam_2') => {
    if (!liveFeed) {
      return (
        <span className="inline-flex items-center gap-1 rounded bg-slate-600 px-2 py-0.5 text-[10px] font-bold tracking-wide text-white">
          <span className="h-1.5 w-1.5 rounded-full bg-white" />
          PAUSED
        </span>
      );
    }
    const isCamLive = streamStatus[camId]?.live;
    return (
      <span
        className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-bold tracking-wide text-white ${
          isCamLive ? 'bg-red-600' : 'bg-slate-700'
        }`}
      >
        <span className="h-1.5 w-1.5 rounded-full bg-white" />
        {isCamLive ? 'LIVE' : 'STANDBY'}
      </span>
    );
  };

  return (
    <div className="min-h-screen bg-[#0f1624] text-slate-100">
      {/* Top Header Bar */}
      <header className="border-b border-[#253047] bg-[#161e2e] px-5 py-3">
        <div className="mx-auto flex max-w-[1440px] items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <Shield className="h-5 w-5 text-slate-400" />
            <h1 className="text-sm font-semibold tracking-tight text-white">
              WorkZone Vision <span className="font-normal text-slate-400">— Simple Monitor</span>
            </h1>
          </div>

          <div className="flex items-center gap-3">
            <span
              data-testid="live-clock"
              className="hidden rounded border border-[#253047] bg-[#101726] px-2.5 py-1 font-mono text-[11px] text-slate-300 sm:inline-block"
            >
              {formattedNow}
            </span>
            <button
              type="button"
              onClick={() => {
                setReportError(null);
                setReportModalOpen(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-md bg-blue-600 px-3.5 py-1.5 text-xs font-medium text-white transition hover:bg-blue-500"
            >
              <FileText className="h-3.5 w-3.5" />
              Generate Report
            </button>

            <div className="flex items-center gap-2 pl-1">
              <span className="text-xs font-medium text-slate-300">Live Feed</span>
              <button
                type="button"
                role="switch"
                aria-checked={liveFeed}
                aria-label="Live Feed"
                onClick={() => {
                  setLiveFeed((prev) => !prev);
                  setStreamVersion(Date.now());
                }}
                className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full transition-colors ${
                  liveFeed ? 'bg-blue-600' : 'bg-slate-600'
                }`}
              >
                <span
                  className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${
                    liveFeed ? 'translate-x-4' : 'translate-x-1'
                  }`}
                />
              </button>
            </div>

            <button
              type="button"
              aria-label="Refresh streams"
              onClick={handleRefresh}
              className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-[#2c3852] bg-[#1c263b] text-slate-300 transition hover:bg-[#24314d] hover:text-white"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </header>

      {/* Main Live Camera Detection Panel */}
      <main className="mx-auto max-w-[1440px] p-5">
        <section className="rounded-xl border border-[#2a3650] bg-[#141c2c] p-4 shadow-xl">
          <h2 className="mb-3.5 text-sm font-semibold text-white">Live Camera Detection</h2>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {CAMERA_CARDS.map((cam) => {
              const isFs = fullscreenCam === cam.id;
              return (
                <div
                  key={cam.id}
                  ref={(el) => {
                    camRefs.current[cam.id] = el;
                  }}
                  className={
                    isFs
                      ? 'fixed inset-0 z-50 flex flex-col bg-[#060a12]'
                      : 'overflow-hidden rounded-lg border border-[#2b3752] bg-[#0e1523]'
                  }
                >
                  <div className="flex items-center justify-between border-b border-[#253047] bg-[#192234] px-3.5 py-2">
                    <span className="text-xs font-medium text-slate-200">{cam.title}</span>
                    <div className="flex items-center gap-2">
                      {isFs && (
                        <span className="rounded bg-[#0f1624] px-2 py-0.5 font-mono text-[11px] text-slate-200">
                          {formattedNow}
                        </span>
                      )}
                      {renderBadge(cam.id)}
                      <button
                        type="button"
                        onClick={() => void toggleFullscreen(cam.id)}
                        aria-label={isFs ? `Exit Fullscreen ${cam.label}` : `Fullscreen ${cam.label}`}
                        title={isFs ? 'Exit Fullscreen (Esc)' : 'View Fullscreen'}
                        className="inline-flex h-6 w-6 items-center justify-center rounded border border-[#2f3d59] bg-[#111929] text-slate-300 transition hover:bg-[#24314d] hover:text-white"
                      >
                        {isFs ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
                      </button>
                    </div>
                  </div>
                  <div
                    onDoubleClick={() => void toggleFullscreen(cam.id)}
                    className={
                      isFs
                        ? 'flex min-h-0 flex-1 items-center justify-center bg-black'
                        : 'aspect-[4/3] w-full cursor-pointer bg-[#0c121e]'
                    }
                  >
                    <LiveCameraPlayer
                      camId={cam.id}
                      alt={cam.title}
                      liveFeed={liveFeed}
                      streamVersion={streamVersion}
                      fmp4Ready={streamStatus[cam.id]?.fmp4_ready}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      </main>

      <ReportDownloadModal
        isOpen={reportModalOpen}
        exporting={exporting}
        errorMessage={reportError}
        onClose={() => {
          if (!exporting) setReportModalOpen(false);
        }}
        onDownload={handleDownloadReport}
      />
    </div>
  );
}

export default App;
