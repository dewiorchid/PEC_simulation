from ..globals import mode, Mode
import time

def DEBUG(*args):
    global mode
    if mode == Mode.DEBUG:
        print('[DEBUG]', end=" ")
        print(*args)
        print('')

def time_function_execution(func, *args, **kwargs):
    
    start_time = time.time()  # Record the start time
    result = func(*args, **kwargs)  # Execute the input function with its arguments
    end_time = time.time()  # Record the end time
    execution_time = (end_time - start_time) * 1000  # Convert to milliseconds
    
    print(f"Execution time: {execution_time:.2f} ms")
    return result  # Return the result of the function

