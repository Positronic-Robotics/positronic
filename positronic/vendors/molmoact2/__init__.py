"""The fields that the MolmoAct2 codec sends, and the keys of the inputs that MolmoAct2 reads."""

# One image field per view, in MolmoAct2's order. An absent view shows the image of the view before it.
VIEWS = ('view_1', 'view_2', 'view_3')

IMAGES = 'images'
# These two have the same name in both.
STATE = 'state'
TASK = 'task'
