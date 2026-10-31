# Maintains a directed acyclic graph (DAG) of pending tasks and a thread pool executor. 
# It dispatches tasks only when all of their dependencies reach completed status or 
# immediately fails them if any dependency fails.