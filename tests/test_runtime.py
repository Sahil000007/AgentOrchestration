import pytest
import subprocess
import signal
from unittest.mock import MagicMock, patch, call

from src.agent.runtime import AgentRuntime, RuntimeState


class TestAgentRuntime:
    def setup_method(self):
        self.runtime = AgentRuntime()

    def test_start_agent(self):
        """Test that an agent starts successfully."""
        with patch('subprocess.Popen') as mock_popen:
            mock_process = MagicMock()
            mock_process.pid = 12345
            mock_process.poll.return_value = None
            mock_popen.return_value = mock_process

            result = self.runtime.start("test-agent", ["python", "agent.py"])

            assert result is True
            assert self.runtime.is_running("test-agent") is True
            assert self.runtime.get_state("test-agent") == RuntimeState.RUNNING

    def test_stop_agent_successfully(self):
        """Test that an agent stops successfully with valid timeout."""
        with patch('subprocess.Popen') as mock_popen:
            mock_process = MagicMock()
            mock_process.pid = 12345
            mock_process.poll.side_effect = [None, 0]  # Running, then stopped
            mock_popen.return_value = mock_process

            # Start the agent first
            self.runtime.start("test-agent", ["python", "agent.py"])

            # Stop with valid timeout
            result = self.runtime.stop("test-agent", timeout=10)

            assert result is True
            assert self.runtime.get_state("test-agent") == RuntimeState.STOPPED
            mock_process.send_signal.assert_called_once_with(signal.SIGTERM)

    def test_stop_rejects_negative_timeout(self):
        """Test that stop rejects negative timeout values (Issue #3224)."""
        with patch('subprocess.Popen') as mock_popen:
            mock_process = MagicMock()
            mock_process.pid = 12345
            mock_process.poll.return_value = None
            mock_popen.return_value = mock_process

            # Start the agent
            self.runtime.start("test-agent", ["python", "agent.py"])

            # Stop with negative timeout should raise ValueError
            with pytest.raises(ValueError, match="timeout must be a positive number"):
                self.runtime.stop("test-agent", timeout=-1)

    def test_stop_rejects_zero_timeout(self):
        """Test that stop rejects zero timeout values (Issue #3224)."""
        with patch('subprocess.Popen') as mock_popen:
            mock_process = MagicMock()
            mock_process.pid = 12345
            mock_process.poll.return_value = None
            mock_popen.return_value = mock_process

            # Start the agent
            self.runtime.start("test-agent", ["python", "agent.py"])

            # Stop with zero timeout should raise ValueError
            with pytest.raises(ValueError, match="timeout must be a positive number"):
                self.runtime.stop("test-agent", timeout=0)

    def test_stop_rejects_none_timeout(self):
        """Test that stop rejects None timeout values (Issue #3224)."""
        with patch('subprocess.Popen') as mock_popen:
            mock_process = MagicMock()
            mock_process.pid = 12345
            mock_process.poll.return_value = None
            mock_popen.return_value = mock_process

            # Start the agent
            self.runtime.start("test-agent", ["python", "agent.py"])

            # Stop with None timeout should raise ValueError
            with pytest.raises(ValueError, match="timeout must be a positive number"):
                self.runtime.stop("test-agent", timeout=None)

    def test_stop_does_not_signal_on_invalid_timeout(self):
        """Test that SIGTERM is NOT sent when timeout validation fails (Issue #3224)."""
        with patch('subprocess.Popen') as mock_popen:
            mock_process = MagicMock()
            mock_process.pid = 12345
            mock_process.poll.return_value = None
            mock_popen.return_value = mock_process

            # Start the agent
            self.runtime.start("test-agent", ["python", "agent.py"])

            # Try to stop with invalid timeout
            with pytest.raises(ValueError):
                self.runtime.stop("test-agent", timeout=-5)

            # Validate that send_signal was never called
            mock_process.send_signal.assert_not_called()

    def test_stop_does_not_call_wait_on_invalid_timeout(self):
        """Test that wait is NOT called when timeout validation fails (Issue #3224)."""
        with patch('subprocess.Popen') as mock_popen:
            mock_process = MagicMock()
            mock_process.pid = 12345
            mock_process.poll.return_value = None
            mock_popen.return_value = mock_process

            # Start the agent
            self.runtime.start("test-agent", ["python", "agent.py"])

            # Try to stop with invalid timeout
            with pytest.raises(ValueError):
                self.runtime.stop("test-agent", timeout=-10)

            # Validate that wait was never called
            mock_process.wait.assert_not_called()

    def test_stop_timeout_expired_kills_process(self):
        """Test that process is killed if SIGTERM times out."""
        with patch('subprocess.Popen') as mock_popen:
            mock_process = MagicMock()
            mock_process.pid = 12345
            mock_process.poll.return_value = None
            mock_process.wait.side_effect = subprocess.TimeoutExpired("python agent.py", 5)
            mock_popen.return_value = mock_process

            # Start the agent
            self.runtime.start("test-agent", ["python", "agent.py"])

            # Stop with timeout that expires
            result = self.runtime.stop("test-agent", timeout=5)

            assert result is True
            mock_process.send_signal.assert_called_once_with(signal.SIGTERM)
            mock_process.kill.assert_called_once()

    def test_get_state_stopped_for_nonexistent_agent(self):
        """Test that state is STOPPED for non-existent agents."""
        state = self.runtime.get_state("nonexistent-agent")
        assert state == RuntimeState.STOPPED

    def test_is_running_false_for_nonexistent_agent(self):
        """Test that is_running returns False for non-existent agents."""
        assert self.runtime.is_running("nonexistent-agent") is False

    def test_validation_happens_before_state_change(self):
        """Test that timeout validation happens before state changes to STOPPING."""
        with patch('subprocess.Popen') as mock_popen:
            mock_process = MagicMock()
            mock_process.pid = 12345
            mock_process.poll.return_value = None
            mock_popen.return_value = mock_process

            # Start the agent
            self.runtime.start("test-agent", ["python", "agent.py"])
            assert self.runtime.get_state("test-agent") == RuntimeState.RUNNING

            # Try to stop with invalid timeout
            with pytest.raises(ValueError):
                self.runtime.stop("test-agent", timeout=-1)

            # State should still be RUNNING (not changed to STOPPING)
            assert self.runtime.get_state("test-agent") == RuntimeState.RUNNING
