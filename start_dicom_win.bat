@echo off
REM Launch the tray app detached and exit the batch immediately
start "" pythonw "%~dp0dicom_video_exporter.py"
exit /b 0