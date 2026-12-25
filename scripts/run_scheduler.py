import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scheduler.daemon import QuantDaemon

if __name__ == "__main__":
    daemon = QuantDaemon()
    daemon.start()
    daemon.loop()
