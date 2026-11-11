import io

import httpx
import pandas as pd


class GlucoClient:
    """Vékony HTTP-kliens a csapatnak: nem kell kézzel JSON-t írni."""

    def __init__(self, base_url="http://localhost:8000"):
        self.http = httpx.Client(base_url=base_url, timeout=30)
        self.controls = {}   # session id -> "bolus" | "basal": melyik mezőt küldi a step

    def _request(self, method, path, **kwargs):
        r = self.http.request(method, path, **kwargs)
        r.raise_for_status()   # 404 / 422 -> httpx.HTTPStatusError, nem csendes hiba
        return r

    def patients(self):
        return self._request("GET", "/patients").json()

    def create(self, **params):
        body = self._request("POST", "/sessions", json=params).json()
        self.controls[body["session_id"]] = body["observation"]["control"]
        return body["session_id"], body["observation"]

    def step(self, sid, action):
        """action: bólus U-ban (control="bolus") vagy bázis U/percben (control="basal")."""
        field = self.controls.get(sid, "bolus")
        b = self._request("POST", f"/sessions/{sid}/step", json={field: action}).json()
        return b["observation"], b["reward"], b["terminated"], b["truncated"], b["info"]

    def metrics(self, sid):
        return self._request("GET", f"/sessions/{sid}/metrics").json()

    def history(self, sid):
        return pd.read_csv(io.StringIO(self._request("GET", f"/sessions/{sid}/history").text))

    def close(self, sid):
        self._request("DELETE", f"/sessions/{sid}")
        self.controls.pop(sid, None)

    def run_episode(self, policy, **params):
        """policy(observation) -> akció (bólus U / bázis U/perc). Visszaadja a metrikákat."""
        sid, obs = self.create(**params)
        try:
            while True:
                obs, reward, terminated, truncated, info = self.step(sid, policy(obs))
                if terminated or truncated:
                    break
            return self.metrics(sid)
        finally:   # hibás policy esetén se maradjon session a szerveren
            self.close(sid)
