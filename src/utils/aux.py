class error_logger: # should test this manually, some systems may demand a flush method to be present
                    # if an error occurs in code and the stack trace given is empty consider looking at here to commeting out the behavior of this

    def __init__(self, f_err, old_stderr):
        self.f_err = f_err
        self.old_stderr = old_stderr

    def write(self, message):
        self.old_stderr.write(message)
        self.f_err.write(message)

def log(f, message):
    print(message)
    f.write("%s\n"%message)
