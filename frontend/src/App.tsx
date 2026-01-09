import { useState, useEffect, useRef, useCallback } from 'react'

type Mode = 'people' | 'vehicle' | 'retail'
type SourceType = 'webcam' | 'upload'

interface Stats {
    [key: string]: number
}

interface WebSocketMessage {
    type: string
    image?: string
    stats?: Stats
    fps?: number
    frame?: number
    error?: string
}

const MODE_LABELS: Record<Mode, string> = {
    people: 'People Counting',
    vehicle: 'Vehicle Tracking',
    retail: 'Retail Analytics'
}

const STAT_LABELS: Record<Mode, Record<string, string>> = {
    people: { in: 'In', out: 'Out', current: 'Current', peak: 'Peak' },
    vehicle: { total: 'Total', cars: 'Cars', trucks: 'Trucks', buses: 'Buses' },
    retail: { active: 'Active', total: 'Total' }
}

function App() {
    const [mode, setMode] = useState<Mode>('people')
    const [sourceType, setSourceType] = useState<SourceType>('webcam')
    const [model, setModel] = useState('yolov8n.pt')
    const [confidence, setConfidence] = useState(0.5)
    const [isConnected, setIsConnected] = useState(false)
    const [isStreaming, setIsStreaming] = useState(false)
    const [imageData, setImageData] = useState<string | null>(null)
    const [stats, setStats] = useState<Stats>({})
    const [fps, setFps] = useState(0)
    const [videoFile, setVideoFile] = useState<File | null>(null)
    const [uploadProgress, setUploadProgress] = useState<string>('')

    const wsRef = useRef<WebSocket | null>(null)
    const videoRef = useRef<HTMLVideoElement | null>(null)
    const canvasRef = useRef<HTMLCanvasElement | null>(null)
    const animationRef = useRef<number | null>(null)

    const connect = useCallback(() => {
        const ws = new WebSocket(`ws://${window.location.hostname}:8000/ws/video`)

        ws.onopen = () => {
            console.log('WebSocket connected')
            setIsConnected(true)
        }

        ws.onmessage = (event) => {
            const data: WebSocketMessage = JSON.parse(event.data)

            if (data.type === 'frame' && data.image) {
                setImageData(`data:image/jpeg;base64,${data.image}`)
                if (data.stats) setStats(data.stats)
                if (data.fps) setFps(data.fps)
            } else if (data.type === 'processed' && data.image) {
                setImageData(`data:image/jpeg;base64,${data.image}`)
                if (data.stats) setStats(data.stats)
            } else if (data.type === 'stopped') {
                setIsStreaming(false)
            } else if (data.type === 'mode_changed') {
                setStats({})
            }
        }

        ws.onclose = () => {
            console.log('WebSocket disconnected')
            setIsConnected(false)
            setIsStreaming(false)
        }

        ws.onerror = (error) => {
            console.error('WebSocket error:', error)
        }

        wsRef.current = ws
    }, [])

    const disconnect = useCallback(() => {
        if (wsRef.current) {
            wsRef.current.close()
            wsRef.current = null
        }
        if (animationRef.current) {
            cancelAnimationFrame(animationRef.current)
            animationRef.current = null
        }
    }, [])

    useEffect(() => {
        return () => disconnect()
    }, [disconnect])

    const handleStart = () => {
        if (sourceType === 'webcam') {
            startWebcam()
        } else if (sourceType === 'upload' && videoFile) {
            startVideoUpload()
        }
    }

    const startWebcam = () => {
        if (!isConnected) {
            connect()
            setTimeout(() => {
                if (wsRef.current?.readyState === WebSocket.OPEN) {
                    wsRef.current.send(JSON.stringify({ action: 'set_mode', mode }))
                    wsRef.current.send(JSON.stringify({ action: 'start_webcam' }))
                    setIsStreaming(true)
                }
            }, 500)
        } else if (wsRef.current?.readyState === WebSocket.OPEN) {
            wsRef.current.send(JSON.stringify({ action: 'set_mode', mode }))
            wsRef.current.send(JSON.stringify({ action: 'start_webcam' }))
            setIsStreaming(true)
        }
    }

    const startVideoUpload = async () => {
        if (!videoFile) return

        // Connect to upload WebSocket
        const ws = new WebSocket(`ws://${window.location.hostname}:8000/ws/upload`)

        ws.onopen = () => {
            console.log('Upload WebSocket connected')
            setIsConnected(true)
            ws.send(JSON.stringify({ action: 'set_mode', mode }))
        }

        ws.onmessage = (event) => {
            const data: WebSocketMessage = JSON.parse(event.data)
            if (data.type === 'processed' && data.image) {
                setImageData(`data:image/jpeg;base64,${data.image}`)
                if (data.stats) setStats(data.stats)
            }
        }

        ws.onclose = () => {
            setIsConnected(false)
            setIsStreaming(false)
        }

        wsRef.current = ws

        // Wait for connection
        await new Promise(resolve => setTimeout(resolve, 500))

        // Create video element to read frames
        const video = document.createElement('video')
        video.src = URL.createObjectURL(videoFile)
        videoRef.current = video

        const canvas = document.createElement('canvas')
        canvasRef.current = canvas

        video.onloadedmetadata = () => {
            canvas.width = video.videoWidth
            canvas.height = video.videoHeight
            video.play()
            setIsStreaming(true)
            processVideoFrame()
        }
    }

    const processVideoFrame = () => {
        const video = videoRef.current
        const canvas = canvasRef.current
        const ws = wsRef.current

        if (!video || !canvas || !ws || video.paused || video.ended) {
            setIsStreaming(false)
            return
        }

        const ctx = canvas.getContext('2d')
        if (ctx && ws.readyState === WebSocket.OPEN) {
            ctx.drawImage(video, 0, 0)
            const imageData = canvas.toDataURL('image/jpeg', 0.8).split(',')[1]
            ws.send(JSON.stringify({ action: 'frame', image: imageData }))
        }

        animationRef.current = requestAnimationFrame(() => {
            setTimeout(processVideoFrame, 33) // ~30 FPS
        })
    }

    const handleStop = () => {
        if (wsRef.current?.readyState === WebSocket.OPEN) {
            wsRef.current.send(JSON.stringify({ action: 'stop' }))
        }
        if (videoRef.current) {
            videoRef.current.pause()
        }
        if (animationRef.current) {
            cancelAnimationFrame(animationRef.current)
        }
        setIsStreaming(false)
    }

    const handleModeChange = (newMode: Mode) => {
        setMode(newMode)
        setStats({})
        if (wsRef.current?.readyState === WebSocket.OPEN) {
            wsRef.current.send(JSON.stringify({ action: 'set_mode', mode: newMode }))
        }
    }

    const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0]
        if (file) {
            setVideoFile(file)
            setUploadProgress(`Selected: ${file.name}`)
        }
    }

    const handleReset = async () => {
        try {
            await fetch(`http://${window.location.hostname}:8000/api/reset`, { method: 'POST' })
            setStats({})
        } catch (error) {
            console.error('Reset failed:', error)
        }
    }

    const currentLabels = STAT_LABELS[mode]

    return (
        <div className="app">
            <header className="header">
                <h1>Object Detection + Tracking</h1>
                <div className="status-indicator">
                    <span className={`status-dot ${isStreaming ? 'active' : ''}`} />
                    <span>{isStreaming ? 'Streaming' : isConnected ? 'Connected' : 'Disconnected'}</span>
                </div>
            </header>

            <main className="main">
                <div className="video-panel">
                    <div className="video-container" style={{ position: 'relative' }}>
                        {imageData ? (
                            <>
                                <img src={imageData} alt="Video stream" />
                                {fps > 0 && <div className="fps-badge">{fps.toFixed(1)} FPS</div>}
                            </>
                        ) : (
                            <div className="video-placeholder">
                                <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                                    <rect x="2" y="4" width="20" height="16" rx="2" />
                                    <circle cx="12" cy="12" r="3" />
                                </svg>
                                <p>Select source and click Start</p>
                            </div>
                        )}
                    </div>
                </div>

                <aside className="sidebar">
                    <section>
                        <h2 className="section-title">Source</h2>
                        <div className="source-toggle">
                            <button
                                className={`source-btn ${sourceType === 'webcam' ? 'active' : ''}`}
                                onClick={() => setSourceType('webcam')}
                                disabled={isStreaming}
                            >
                                Webcam
                            </button>
                            <button
                                className={`source-btn ${sourceType === 'upload' ? 'active' : ''}`}
                                onClick={() => setSourceType('upload')}
                                disabled={isStreaming}
                            >
                                Upload
                            </button>
                        </div>
                        {sourceType === 'upload' && (
                            <div className="upload-section">
                                <input
                                    type="file"
                                    accept="video/*"
                                    onChange={handleFileChange}
                                    disabled={isStreaming}
                                    id="video-upload"
                                    style={{ display: 'none' }}
                                />
                                <label htmlFor="video-upload" className="upload-btn">
                                    Choose Video
                                </label>
                                {uploadProgress && <p className="upload-status">{uploadProgress}</p>}
                            </div>
                        )}
                    </section>

                    <div className="divider" />

                    <section>
                        <h2 className="section-title">Mode</h2>
                        <div className="mode-options">
                            {(Object.keys(MODE_LABELS) as Mode[]).map((m) => (
                                <button
                                    key={m}
                                    className={`mode-button ${mode === m ? 'active' : ''}`}
                                    onClick={() => handleModeChange(m)}
                                    disabled={isStreaming}
                                >
                                    {MODE_LABELS[m]}
                                </button>
                            ))}
                        </div>
                    </section>

                    <div className="divider" />

                    <section>
                        <h2 className="section-title">Statistics</h2>
                        <div className="stats-grid">
                            {Object.entries(currentLabels).map(([key, label]) => (
                                <div key={key} className="stat-card">
                                    <div className="stat-label">{label}</div>
                                    <div className="stat-value">{stats[key] ?? 0}</div>
                                </div>
                            ))}
                        </div>
                    </section>

                    <div className="divider" />

                    <section>
                        <h2 className="section-title">Settings</h2>
                        <div className="setting-group">
                            <label className="setting-label">Model</label>
                            <select
                                className="setting-select"
                                value={model}
                                onChange={(e) => setModel(e.target.value)}
                                disabled={isStreaming}
                            >
                                <option value="yolov8n.pt">YOLOv8 Nano (Fast)</option>
                                <option value="yolov8s.pt">YOLOv8 Small</option>
                                <option value="yolov8m.pt">YOLOv8 Medium</option>
                                <option value="yolov8l.pt">YOLOv8 Large</option>
                            </select>
                        </div>
                        <div className="setting-group">
                            <label className="setting-label">Confidence</label>
                            <input
                                type="range"
                                className="setting-slider"
                                min="0.1"
                                max="1"
                                step="0.05"
                                value={confidence}
                                onChange={(e) => setConfidence(parseFloat(e.target.value))}
                                disabled={isStreaming}
                            />
                            <div className="setting-value">{(confidence * 100).toFixed(0)}%</div>
                        </div>
                    </section>

                    <div className="controls">
                        <div className="control-buttons">
                            {!isStreaming ? (
                                <button
                                    className="btn btn-primary"
                                    onClick={handleStart}
                                    disabled={sourceType === 'upload' && !videoFile}
                                >
                                    Start
                                </button>
                            ) : (
                                <button className="btn btn-danger" onClick={handleStop}>
                                    Stop
                                </button>
                            )}
                            <button className="btn btn-secondary" onClick={handleReset} disabled={isStreaming}>
                                Reset
                            </button>
                        </div>
                    </div>
                </aside>
            </main>
        </div>
    )
}

export default App
