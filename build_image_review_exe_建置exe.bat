@echo off
call "%~dp0build_image_review_exe.bat" %*
exit /b %errorlevel%
