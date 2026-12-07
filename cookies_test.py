def get_cookies(important = [
    "remember_user_token",
    "rl_user_id",
    "afUserId",
    "ab.storage.userId.c7cca5c1-d2b5-4a33-9307-cfe8427a0917",
    "intercom-id-qmdeaj0t",
    "intercom-session-qmdeaj0t",
    "intercom-device-id-qmdeaj0t",
    "pp_uuid",
    "_vwo_uuid",
    "_vwo_uuid_v2",
    "rl_anonymous_id",
    "ab.storage.deviceId.c7cca5c1-d2b5-4a33-9307-cfe8427a0917",
    "_clck",
    "_uetvid",
    "_fbp",
    "_scid",
    "_rdt_uuid",
    "_twpid",
    "_uetsid",
]):
    rawdata = open('cookies.txt').read()
    cookies = dict(i.split('=', 1) for i in rawdata.split('; '))
    if important:
        cookies = {k: v for k, v in cookies.items() if k in important}
    return cookies