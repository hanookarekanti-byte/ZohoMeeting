from getpass import getpass

from argon2 import PasswordHasher


def main() -> None:
    password = getpass("New MeetingIQ password: ")
    confirmation = getpass("Confirm password: ")
    if not password:
        raise SystemExit("Password must not be empty.")
    if len(password) > 1024:
        raise SystemExit("Password must be at most 1024 characters.")
    if password != confirmation:
        raise SystemExit("Passwords do not match.")

    password_hash = PasswordHasher().hash(password)
    print("\nSet this value as a server-side secret:")
    print(f"MEETINGIQ_LOGIN_PASSWORD_HASH={password_hash}")


if __name__ == "__main__":
    main()
