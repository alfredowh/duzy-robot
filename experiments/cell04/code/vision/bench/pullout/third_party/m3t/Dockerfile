# M3T (DLR-RM/3DObjectTracking, MIT) + Kosma's headless m3t_port_tracker, built in a throw-away Ubuntu 22.04 image.
# Build context (made by ../build_m3t.sh): this Dockerfile, entrypoint.sh, m3t_app/ (team repo perception/m3t_pose_estimation, read only copy), m3t_no_xfeatures2d.patch.
# CPU only: rendering goes through Xvfb + Mesa llvmpipe, so it does not touch a GPU (the Brev L40S is shared with vLLM and Isaac jobs).
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates libeigen3-dev libglew-dev libglfw3-dev libopencv-dev libomp-dev \
      xvfb xauth libgl1-mesa-dri libglx-mesa0 libegl1 \
    && rm -rf /var/lib/apt/lists/*
ARG M3T_COMMIT
RUN git clone https://github.com/DLR-RM/3DObjectTracking.git /opt/3DObjectTracking \
    && git -C /opt/3DObjectTracking checkout "${M3T_COMMIT}"
COPY m3t_no_xfeatures2d.patch /opt/m3t_no_xfeatures2d.patch
RUN cd /opt/3DObjectTracking && git apply /opt/m3t_no_xfeatures2d.patch
COPY m3t_app /opt/m3t_app
RUN mkdir -p /opt/m3t_app/build && cd /opt/m3t_app/build \
    && cmake .. -DM3T_DIR=/opt/3DObjectTracking/M3T -DCMAKE_BUILD_TYPE=Release \
    && make -j4 m3t_port_tracker \
    && cp m3t_port_tracker /usr/local/bin/m3t_port_tracker
COPY entrypoint.sh /usr/local/bin/m3t_entry.sh
RUN chmod +x /usr/local/bin/m3t_entry.sh
WORKDIR /work
ENTRYPOINT ["/usr/local/bin/m3t_entry.sh"]
