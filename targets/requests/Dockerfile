# Sandbox image for the psf/requests target library.
#   docker build -t distillcode/requests targets/requests
FROM python:3.11-slim

# A release tarball, not a clone: there is no git history in the container that
# could show the agent how the code looked without the bug.
ADD https://github.com/psf/requests/archive/refs/tags/v2.32.3.tar.gz /tmp/src.tar.gz
RUN mkdir -p /workspace/repo \
    && tar -xzf /tmp/src.tar.gz -C /workspace/repo --strip-components=1 \
    && rm /tmp/src.tar.gz
WORKDIR /workspace/repo

# Upstream leaves the Flask/Werkzeug/httpbin stack unpinned, so constraints.txt
# freezes it: the same task must give the same test results on every build.
COPY constraints.txt /workspace/constraints.txt
RUN pip install --no-cache-dir -c /workspace/constraints.txt -r requirements-dev.txt

# Fail the build if tests would import some other copy of the library.
RUN python -c "import requests; assert requests.__file__.startswith('/workspace/repo/'), requests.__file__"

CMD ["sleep", "infinity"]
