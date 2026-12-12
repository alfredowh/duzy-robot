# Reference

## The client

::: cell_api.Cell

## Errors

::: cell_api.CellError

::: cell_api.NoAnswer

::: cell_api.Unreachable

## The wire protocol

What travels between `Cell` and the cell's gateway: you don't need it to use the client.

::: cell_api.protocol
    options:
      members:
        - PORT
        - COMMANDS
        - CALIBRATION_STEPS
        - MOUNTS
        - request
        - parse_request
        - reply
        - parse_reply
        - ProtocolError
