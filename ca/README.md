# Extra CA certificates

Drop a PEM bundle here and pass its filename at build time when your network
intercepts TLS (a corporate egress proxy, or a sandboxed CI runner):

    docker build --target model --build-arg EXTRA_CA_BUNDLE=corp-proxy.crt .

Without the build arg nothing is installed and the image uses the distribution
trust store. Certificates in this directory are not committed.
