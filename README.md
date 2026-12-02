# PanelWatch
Visual monitoring for systems you can't put an agent on.

This is a highly customizable GPLv3 software designed for visibility, AI analysis, and notifications into systems that have vendor or certification lock (lab instruments, medical devices, industrial controllers), run on legacy software (old OS, proprietary firmware), or do not have an interface (analog gauges, appliances with no API support).

PanelWatch does not install anything on the system being watched. It does not need credentials, an agent, or an API on the target system. A camera just looks at the screen.

**Privacy Notice**
PanelWatch is for monitoring your own systems and devices: dashboards, displays, and equipment you own or are authorized to monitor.
It is not for watching people, capturing other people's screens, or getting data out of systems you aren't permitted to export from. Sending images to a cloud API defeats the purpose of an air gap. In regulated, classified, or otherwise controlled environments, get approval from the system owner and security team first. Check the terms and conditions of the software or appliance that you plan on monitoring with PanelWatch before proceeding.

**Good for**
- Legacy or vendor-locked systems with no API.
- Machine displays, gauges, and lab or industrial equipment.
- Long running job status screens.
- Isolated lab networks that you own.

**Features**
- Change detection: runs locally on tiny thumbnails at no cost, so you only pay for API calls when the display actually changes.
- Two decoding models: **vision** sends the photo to Gemini (most accurate), and **ocr** runs Tesseract locally and only sends the text (cheaper).
- Flexible schedule: Send trigger can be a detected change, on a timer, or both.
- Privacy pixelation: Faces are pixelated locally before anything is saved or sent.
- Customizable model fallback: You decide which models to use first, and what to fall back to.
- Phone and web alerts: Through NFTY.

**Getting Started**
On the machine that will run PanelWatch (not to be confused with the target machine):
- Download the script.
- pip install opencv-python google-genai requests.
- (if using ocr mode) install Tesseract + pip install pytesseract.
- setx GEMINI_API_KEY "your-key"   (then open a new terminal).
- Phone or desktop: install ntfy or visit the web app, subscribe to NTFY_TOPIC that you set. Update the script with your NFTY topic.
- Review the script to customize your instance. Read inline comments for further instruction.

**RUN**
-python screen_reader_vision.py
-Ctrl+C to stop

**License**
PanelWatch is licensed under the GNU General Public License v3.0. You're free to use, modify, and fork it. If you distribute a modified version, it must also be GPLv3 and keep the original copyright notice.
Copyright (C) 2026 ashdehart

**Third-party tools**
-Face detection: YuNet from OpenCV Zoo (MIT license)
-OpenCV (Apache 2.0)
-Tesseract OCR (Apache 2.0)
 
