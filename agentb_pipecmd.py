
import subprocess, sys
FF = r"C:\\Users\\cyliu99\\AppData\\Local\\Microsoft\\WinGet\\Packages\\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\\ffmpeg-9.0-full_build\\bin\\ffmpeg.exe"
png = r"D:/AI-Work/h3-speed-o87/agent-c/keyframes/kf0_0.1s.png"
p = subprocess.Popen([FF, "-v", "error", "-nostdin", "-i", png, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
data = p.communicate()[0]
print("PIPE_BYTES", len(data), "RC", p.returncode)
