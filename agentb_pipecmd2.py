
import subprocess
FF = r"C:\Users\cyliu99\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0-full_build\bin\ffmpeg.exe"
png = r"D:/AI-Work/h3-speed-o87/agent-c/keyframes/kf0_0.1s.png"
p = subprocess.Popen([FF, "-v", "error", "-nostdin", "-i", png, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
data = p.communicate()[0]
open(r"D:/AI-Work/tela-wt-b/agentb_pipe_result.txt", "w").write(f"PIPE_BYTES {len(data)} RC {p.returncode}\n")
