import unittest
from unittest.mock import call, patch

from voice_input import services


class ServicesStartStopRestartTests(unittest.TestCase):
    def setUp(self):
        for p in (patch.object(services, "run_systemctl"),
                  patch.object(services, "ready")):
            p.start()
            self.addCleanup(p.stop)
        self.ctl = services.run_systemctl
        self.ready = services.ready

    def test_start_not_ready_raises_and_never_calls_systemctl(self):
        self.ready.return_value = False
        with self.assertRaises(RuntimeError):
            services.start()
        self.ctl.assert_not_called()

    def test_start_ready_starts_every_core_service(self):
        self.ready.return_value = True
        services.start()
        self.assertEqual(self.ctl.call_args_list,
                         [call("start", s) for s in services.CORE_SERVICES])

    def test_stop_reverses_core_services_without_check(self):
        services.stop()
        self.assertEqual(self.ctl.call_args_list,
                         [call("stop", s, check=False) for s in reversed(services.CORE_SERVICES)])

    def test_restart_ready_restarts_every_core_service(self):
        self.ready.return_value = True
        services.restart()
        self.assertEqual(self.ctl.call_args_list,
                         [call("restart", s) for s in services.CORE_SERVICES])

    def test_restart_not_ready_stops(self):
        self.ready.return_value = False
        services.restart()
        self.assertEqual(self.ctl.call_args_list,
                         [call("stop", s, check=False) for s in reversed(services.CORE_SERVICES)])

    def test_quit_all_is_stop_alias(self):
        self.assertIs(services.quit_all, services.stop)


if __name__ == "__main__":
    unittest.main()
