"""The fake ssh's host keys (tests/fakes/ssh holds the same three): public halves of throwaway
ed25519 keys, made for the tests."""

# pragma: allowlist nextline secret
_A = "AAAAC3NzaC1lZDI1NTE5AAAAIC02AGRLjOZcRTbQevWHaB5ZR2u7VHnccBTN1/C6XueO"
# pragma: allowlist nextline secret
_B = "AAAAC3NzaC1lZDI1NTE5AAAAIKWA4G7DWFgvVUAZUfsP0YWr7OkT5gdWorrnr1/fKS87"
# pragma: allowlist nextline secret
_C = "AAAAC3NzaC1lZDI1NTE5AAAAIHfqMkx1IU585yxodVE4yIOq8HVod9pN+mTrae9hj9Ko"
HOST_KEYS = {"A": _A, "B": _B, "C": _C}
