# Wraps task records to provide the client-facing TaskHandle interface, 
# exposing .task_id, .keys, .done(), and .wait(timeout_ms) methods.


class TaskHandle:
    """Returned at once by ``pull`` / ``push`` (section 5.2: ``Task``).

    ``wait()`` returns ``Values`` for a pull and ``Ack`` for a push.  ``keys``
    lets a later push reuse this handle's keys: ``push(hp, g, deps=[hp])``.
    """

    def __init__(self, record, keys):
        self._record = record
        self.task_id = record.task_id
        self.keys = keys

    # A timeout does not cancel the task, so wait() can be called again.
    def wait(self, timeout_ms=None):
        return self._record.wait(timeout_ms)

    def done(self):
        return self._record.done()
