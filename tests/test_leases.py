import threading

from leases import Heartbeat


def test_heartbeat_keeps_renewing_until_stopped():
    renewals = []
    three_renewals = threading.Event()

    def renew() -> bool:
        renewals.append(1)
        if len(renewals) == 3:
            three_renewals.set()
        return True

    heartbeat = Heartbeat(renew, interval_s=0.01)
    heartbeat.start()
    assert three_renewals.wait(timeout=1)
    heartbeat.stop()
    assert not heartbeat.lost.is_set()


def test_heartbeat_stops_and_flags_when_renewal_fails():
    heartbeat = Heartbeat(lambda: False, interval_s=0.01)
    heartbeat.start()
    heartbeat.thread.join(timeout=1)
    assert heartbeat.lost.is_set()
    assert not heartbeat.thread.is_alive()
