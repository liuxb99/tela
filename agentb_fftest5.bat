@echo off
"C:/Users/cyliu99/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-9.0-full_build/bin/ffmpeg.exe" -v error -nostdin -i "D:/AI-Work/h3-speed-o87/agent-c/keyframes/kf0_0.1s.png" -f rawvideo -pix_fmt rgb24 - > "D:/AI-Work/tela-wt-b/agentb_fftest5.raw" 2>&1
echo DONE %ERRORLEVEL%
