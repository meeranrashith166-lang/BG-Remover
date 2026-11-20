"""
BG Remover - License & Subscription Manager (Polar.sh Edition)
Provides hardware-locked activation, encrypted local leases, Polar License Key API integration,
and a 14-day offline grace period.
"""

import os
import json
import base64
import hashlib
import platform
import subprocess
import time
import urllib.request
import urllib.parse
import urllib.error
import uuid

POLAR_API_BASE = "https://api.polar.sh/v1"
# Polar Organization ID for BG Remover
POLAR_ORGANIZATION_ID = os.getenv("POLAR_ORGANIZATION_ID", "a91c3bef-5e92-4ef8-9d6f-b5c3451150a9")
OFFLINE_GRACE_PERIOD_DAYS = 14

# Developer test keys for local verification & development
DEMO_TEST_KEYS = {
    "DEMO-PRO-2026-TEST-KEY": "meeranrashith166@gmail.com",
    "PRO-TRIAL-MEERAN-2026": "meeranrashith166@gmail.com"
}


def compute_hardware_id() -> str:
    """Computes a unique SHA-256 machine hash based on BIOS UUID, MachineGuid, and CPU."""
    elements = [platform.node(), platform.processor(), platform.machine()]

    if platform.system() == "Windows":
        # 1. Try Windows MachineGuid from Registry
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography") as key:
                guid, _ = winreg.QueryValueEx(key, "MachineGuid")
                if guid:
                    elements.append(str(guid))
        except Exception:
            pass

        # 2. Try BIOS Serial Number via PowerShell
        try:
            cmd = 'powershell -NoProfile -Command "(Get-CimInstance Win32_BIOS).SerialNumber"'
            serial = subprocess.check_output(cmd, shell=True, timeout=3).decode().strip()
            if serial and serial.lower() not in ["to be filled by o.e.m.", "default string", "none", "0"]:
                elements.append(serial)
        except Exception:
            pass

    # Fallback to MAC address
    elements.append(str(uuid.getnode()))

    raw_combined = "|".join(elements)
    return hashlib.sha256(raw_combined.encode("utf-8")).hexdigest()


def get_lease_filepath() -> str:
    """Returns the path to the encrypted license lease file."""
    user_data = os.path.join(os.getenv("LOCALAPPDATA", ""), "BG Remover")
    os.makedirs(user_data, exist_ok=True)
    return os.path.join(user_data, "license.dat")


class LicenseManager:
    def __init__(self):
        self.hwid = compute_hardware_id()
        self.lease_path = get_lease_filepath()

    def activate_online(self, license_key: str) -> tuple[bool, str]:
        """Activates a license key with Polar.sh (or local developer test keys)."""
        key = (license_key or "").strip()
        if not key:
            return False, "Please enter a valid license key."

        # Support developer / preview demo keys for immediate testing
        if key.upper() in DEMO_TEST_KEYS:
            lease = {
                "key": key.upper(),
                "instance_id": f"demo-inst-{self.hwid[:8]}",
                "customer_email": DEMO_TEST_KEYS[key.upper()],
                "last_verified": time.time(),
                "hwid": self.hwid,
                "status": "active",
                "is_demo": True
            }
            self._write_lease(lease)
            return True, "License activated successfully! Pro features unlocked."

        if POLAR_ORGANIZATION_ID == "YOUR_POLAR_ORGANIZATION_ID":
            return False, "Polar Organization ID is not configured yet. For local testing, use key: DEMO-PRO-2026-TEST-KEY"

        payload = json.dumps({
            "key": key,
            "organization_id": POLAR_ORGANIZATION_ID,
            "label": f"PC ({self.hwid[:8]})"
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{POLAR_API_BASE}/customer-portal/license-keys/activate",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "BGRemover/6.0 (Windows)"
            }
        )

        try:
            with urllib.request.urlopen(req, timeout=12) as response:
                result = json.loads(response.read().decode("utf-8"))
                activation_id = result.get("id", "")
                lic_data = result.get("license_key", {})
                cust_email = lic_data.get("user_id", "")

                lease = {
                    "key": key,
                    "instance_id": activation_id,
                    "customer_email": cust_email,
                    "last_verified": time.time(),
                    "hwid": self.hwid,
                    "status": "active",
                    "is_demo": False
                }
                self._write_lease(lease)
                return True, "License activated successfully! Pro features unlocked."

        except urllib.error.HTTPError as err:
            try:
                body = json.loads(err.read().decode("utf-8"))
                detail = body.get("detail", body.get("error", f"HTTP Error {err.code}"))
                if isinstance(detail, list) and len(detail) > 0:
                    detail = detail[0].get("msg", str(detail))
                return False, f"Activation error: {detail}"
            except Exception:
                return False, f"Server responded with error code {err.code}."
        except Exception as err:
            return False, f"Could not connect to activation server: {err}"

    def is_license_valid(self) -> tuple[bool, str]:
        """Validates the local lease with an offline grace period (14 days)."""
        if not os.path.exists(self.lease_path):
            return False, "Unlicensed (Community Edition)"

        try:
            lease = self._read_lease()
            if not lease:
                return False, "Unlicensed"

            # Verify machine hardware binding
            if lease.get("hwid") != self.hwid:
                return False, "License file belongs to another computer."

            if lease.get("status") != "active":
                return False, "License is inactive."

            # Demo key validation
            if lease.get("is_demo"):
                return True, "Pro Active (Developer Test License)"

            elapsed_days = (time.time() - lease.get("last_verified", 0)) / (24 * 3600)
            if elapsed_days < OFFLINE_GRACE_PERIOD_DAYS:
                days_left = max(0, int(OFFLINE_GRACE_PERIOD_DAYS - elapsed_days))
                return True, f"Pro Active (Offline grace: {days_left} days remaining)"

            # Grace period elapsed -> revalidate online silently
            return self.verify_online()
        except Exception:
            return False, "Corrupted license data."

    def verify_online(self) -> tuple[bool, str]:
        """Pings Polar.sh to verify that subscription is still active."""
        lease = self._read_lease()
        if not lease:
            return False, "No active license."

        if lease.get("is_demo"):
            return True, "Pro Active (Developer Test License)"

        if POLAR_ORGANIZATION_ID == "YOUR_POLAR_ORGANIZATION_ID":
            return True, "Pro Active (Config Mode)"

        payload = json.dumps({
            "key": lease.get("key", ""),
            "organization_id": POLAR_ORGANIZATION_ID,
            "activation_id": lease.get("instance_id", "")
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{POLAR_API_BASE}/customer-portal/license-keys/validate",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "BGRemover/6.0 (Windows)"
            }
        )

        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                lic_data = res.get("license_key", {})
                status = lic_data.get("status", "granted")
                if status == "granted":
                    lease["last_verified"] = time.time()
                    self._write_lease(lease)
                    return True, "Pro Active (Subscription Verified)"

                # License expired or revoked
                lease["status"] = "expired"
                self._write_lease(lease)
                return False, "Subscription has expired or been cancelled."
        except urllib.error.HTTPError as err:
            if err.code in (400, 403, 404):
                lease["status"] = "expired"
                self._write_lease(lease)
                return False, "Subscription has expired or is no longer valid."
            # Other HTTP errors (e.g. 500, 503) -> allow temporary offline grace
            return True, "Pro Active (Temporary Offline Mode)"
        except Exception:
            # Server unreachable (user offline): allow temporary grace so user is not blocked
            return True, "Pro Active (Temporary Offline Mode)"

    def deactivate_license(self) -> tuple[bool, str]:
        """Deactivates license key on Polar.sh so it can be used on another PC."""
        lease = self._read_lease()
        if not lease:
            return True, "No license was active."

        key = lease.get("key", "")
        instance_id = lease.get("instance_id", "")

        if lease.get("is_demo"):
            if os.path.exists(self.lease_path):
                os.remove(self.lease_path)
            return True, "License deactivated."

        if POLAR_ORGANIZATION_ID != "YOUR_POLAR_ORGANIZATION_ID":
            payload = json.dumps({
                "key": key,
                "organization_id": POLAR_ORGANIZATION_ID,
                "activation_id": instance_id
            }).encode("utf-8")

            req = urllib.request.Request(
                f"{POLAR_API_BASE}/customer-portal/license-keys/deactivate",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "BGRemover/6.0 (Windows)"
                }
            )

            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    pass
            except Exception:
                pass

        if os.path.exists(self.lease_path):
            os.remove(self.lease_path)

        return True, "License deactivated successfully."

    def get_license_info(self) -> dict:
        """Returns details of the active license."""
        lease = self._read_lease()
        if not lease:
            return {}
        return {
            "key": lease.get("key", "")[:8] + "..." + lease.get("key", "")[-4:] if lease.get("key") else "None",
            "email": lease.get("customer_email", "N/A"),
            "status": lease.get("status", "inactive"),
            "hwid": self.hwid[:12]
        }

    def _write_lease(self, data: dict):
        raw = json.dumps(data).encode("utf-8")
        # Symmetric XOR masking with hardware ID + base64 encoding
        key_bytes = self.hwid.encode("utf-8")
        masked = bytes(b ^ key_bytes[i % len(key_bytes)] for i, b in enumerate(raw))
        with open(self.lease_path, "wb") as f:
            f.write(base64.b64encode(masked))

    def _read_lease(self) -> dict:
        if not os.path.exists(self.lease_path):
            return {}
        try:
            with open(self.lease_path, "rb") as f:
                raw_b64 = f.read().strip()
            masked = base64.b64decode(raw_b64)
            key_bytes = self.hwid.encode("utf-8")
            unmasked = bytes(b ^ key_bytes[i % len(key_bytes)] for i, b in enumerate(masked))
            return json.loads(unmasked.decode("utf-8"))
        except Exception:
            return {}
