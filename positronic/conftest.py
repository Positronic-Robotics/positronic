from positronic.drivers.tests import vendor_stubs

# Each test of the session sees the stubs. A job that installs an extra keeps the real package of that extra.
vendor_stubs.install()
