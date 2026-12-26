# Stock Analyzer Pro — Portable Transfer & Setup Guide

This folder (`stock-market-analyzer-portable`) is a complete, self-contained copy of the Stock Analyzer Pro Python + HTML application with zero hardcoded computer paths.

## Step 1: Copy to the Other Laptop
1. Transfer **`stock-market-analyzer-portable.zip`** (or the entire **`stock-market-analyzer-portable`** folder) to the new laptop via USB drive, AirDrop, Google Drive, or network share.
2. On the new laptop, extract the `.zip` archive into a normal folder (for example, `Documents/stock-market-analyzer-portable` or `Desktop/stock-market-analyzer-portable`).
   - *Tip:* Using the `.zip` preserves macOS execute permissions on `.command` and `.sh` files when copying across USB drives.

---

## Step 2: Make Sure Python 3.10+ Is Installed
- **Windows:** Download from https://www.python.org/downloads/windows/ and **check "Add python.exe to PATH"** during installation.
- **macOS:** Check in Terminal with `python3 --version`. If missing, install from https://www.python.org/downloads/macos/ or run `brew install python`.
- **Linux (Ubuntu/Debian):** Install `python3`, `python3-venv`, and `python3-pip` (e.g., `sudo apt install python3 python3-venv python3-pip`).

*(An internet connection is needed on first run to download Python packages and to fetch live stock prices.)*

---

## Step 3A: One-Click Run (Automatic First-Time Setup)

### On Windows
- **Full App (HTML UI + Streamlit Dashboard):** Double-click **`Setup_and_Run_Windows.bat`**
- **HTML App + Live Python API only:** Double-click **`Start_HTML_App_Windows.bat`**

On the first run, the script automatically creates an isolated `.venv` virtual environment, installs all libraries from `requirements.txt`, starts the server(s), and opens your browser.

### On macOS
- **Full App (HTML UI + Streamlit Dashboard):** Double-click **`Setup_and_Run_Mac.command`**
- **HTML App + Live Python API only:** Double-click **`Start_Stock_Analyzer.command`**

> **First-time macOS Gatekeeper / permission note:**
> If macOS blocks a `.command` file downloaded/copied from another Mac, right-click the `.command` file → click **Open** → click **Open**.
> If macOS says permission denied (for example after copying via a FAT32 USB drive without zipping), run once in Terminal inside this folder:
> ```bash
> chmod +x *.command *.sh
> ```

---

## Step 3B: Manual Terminal / Command Prompt Procedure (Any OS)

Open **Terminal** (macOS/Linux) or **Command Prompt / PowerShell** (Windows) inside the copied folder:

### 1. Create and activate a virtual environment
**macOS / Linux:**
```bash
cd /path/to/stock-market-analyzer-portable
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (Command Prompt):**
```cmd
cd C:\path\to\stock-market-analyzer-portable
py -3 -m venv .venv
.venv\Scripts\activate
```

### 2. Install required Python libraries (one-time)
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the application servers
You can run **either** or **both** interfaces:

- **Start HTML App + Live Python API Bridge (`port 8502`, required for live NSE/BSE/US quotes in HTML mode & iPad access):**
  ```bash
  python api_server.py 8502
  ```
  Then open **http://127.0.0.1:8502/** in your browser.

- **Start Streamlit Python Dashboard (`port 8501`, open a second terminal window with `.venv` activated):**
  ```bash
  python -m streamlit run app.py --server.port 8501
  ```
  Then open **http://localhost:8501/** in your browser.

*(On macOS/Linux you can also simply run `./run.sh` in Terminal after `chmod +x *.sh *.command`.)*

---

## Accessing from iPad / Phone on the Same Wi-Fi
When `api_server.py` starts, look at the `Network:` line printed in the terminal / `stock_api_8502.log`, e.g.:
`http://192.168.1.25:8502/`
Open that URL in Safari on your iPad while both devices are on the same Wi-Fi network. (On Windows, allow Python through Windows Defender Firewall when prompted for Private networks.)

## Verifying the Installation (Optional)
With the virtual environment activated:
```bash
python -m unittest discover -s tests -v
```
