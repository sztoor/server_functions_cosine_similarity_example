
# To run this code, you need to have the FEDn Python libraries installed. 
from fedn import APIClient

# Connect to the Studio project and verify the host name according to your project’s endpoint. 
# Remember to set the Client Admin Token. For detailed instructions, refer to the Scaleout platform documentation:
# https://docs.scaleoutsystems.com/en/stable/apiclient.html
try:
    client = APIClient(host="api.fedn.scaleoutsystems.com/serverfunctiontest-fedn-reducer", secure=True, verify=True)

except Exception as e:
    print("[ERROR] Unable to connect to the Studio project. Check your host name and internet connection.")
    sys.exit(1)

from server_functions import ServerFunctions

# In case you want to set a new compute package and seed model.
#client.set_active_package("package.tgz", helper="numpyhelper", name="my-package")
#client.set_active_model("seed.npz")

# This will start a new session with the default parameters.
client.start_session(server_functions=ServerFunctions)

