"""Shared arm modules that also run in an isolated interpreter without Positronic installed.

A simulator puts this folder on the ``PYTHONPATH`` of its env server and imports a module by its bare name. So a module
here uses only Python and numpy, and imports nothing from Positronic.
"""
