"""Loads .env, so that every module (agent, evaluation, web interface, MCP server) works when started alone."""
import os

if os.path.exists(".env"):
    for line in open(".env", encoding="utf-8-sig"):
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
