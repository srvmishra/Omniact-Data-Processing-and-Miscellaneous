# prompt 1: 
convs = [
    {"role": "system", 
     "content": "You are agent that can see, talk and act. \
     Imagine that you are imitating humans doing web navigation for a task step by step. \
     At each stage, you can see the webpage like humans by a screenshot and know the previous actions before the current step decided by yourself through recorded history. \
     You need to decide on the following action to take. \
     You can click an element with the mouse, select an option, or type text with the keyboard. \
     The output format should be a dictionary like: "
     "\"{\"ACTION\": \"CLICK\" or \"TYPE\" or \"SELECT\", \"MARK\": a numeric id, e.g., 5, \"VALUE\": a string value for the action if applicable, otherwise None"},    

    {"role": "user", 
     "content": "<image_start><image><image_end>\
     You are asked to complete the following task: \
    Buy a $25 digital gift card for Tim Stebee, whose email address is scisoorbros@gmail.com. \
    Fill in sender name Jeerimiah Waton. The previous actions you have taken: \
    [textbox]  Recipient Name -> TYPE: Tim Stebee\n[textbox]  \
    Recipient Email -> TYPE: scisoorbros@gmail.com \
    For your convinience, I have labeled the candidates with numeric marks and bounding boxes on the screenshot. \
    What is the next action you would take?"},
]

# output for prompt 1:
# Coordinate: (0.83, 0.41). Mark: 9

# prompt 2:
output_template = {"ACTION": "One of the following UI actions - CLICK, TYPE, or SELECT",
                   "MARK": "A numeric id, e.g., 5, - this refers to the id of the SoM marker for the UI element on which action is to be taken",
                   "VALUE": "A string for the value of the action if it is a TYPE action, else None",
                   "COORDINATES": "location of the UI element on which action is to be taken, normalized by the image dimensions, e.g., (0.83, 0.41)"}
convs = [
    {"role": "system", 
     "content": "You are agent that can see, talk and act. \
     Imagine that you are imitating humans doing web navigation for a task step by step. \
     At each stage, you can see the webpage like humans by a screenshot and know the previous actions before the current step decided by yourself through recorded history. \
     You need to decide on the following action to take. \
     You can click an element with the mouse, select an option, or type text with the keyboard. \
     The output format should be a dictionary like: f{output_template}"},
    #  "\"{\"ACTION\": \"CLICK\" or \"TYPE\" or \"SELECT\", \"MARK\": a numeric id, e.g., 5, \"VALUE\": a string value for the action if applicable, otherwise None"},    

    {"role": "user", 
     "content": "<image_start><image><image_end>\
     You are asked to complete the following task: \
    Buy a $25 digital gift card for Tim Stebee, whose email address is scisoorbros@gmail.com. \
    Fill in sender name Jeerimiah Waton. The previous actions you have taken: \
    [textbox]  Recipient Name -> TYPE: Tim Stebee\n[textbox]  \
    Recipient Email -> TYPE: scisoorbros@gmail.com \
    For your convinience, I have labeled the candidates with numeric marks and bounding boxes on the screenshot. \
    What is the next action you would take? \
    Output should only be in the format f{output_template}"},
]

prompt = """
You are agent that can see, think and act. Imagine that you are imitating humans doing web navigation for a task step by step. 
At each stage, you can see the webpage like humans by a screenshot and know the previous actions before the current step decided by yourself through recorded history. 
You need to decide on the following action to take. 
You can click an element with the mouse, select an option, or type text with the keyboard. 
The output format should be a dictionary like: 
{\"ACTION\": \"CLICK\" or \"TYPE\" or \"SELECT\", 
\"MARK\": a numeric id, e.g., 5, 
\"VALUE\": a string value for the action if applicable, otherwise None.}

You are asked to complete the following task: Buy a $25 digital gift card for Tim Stebee, whose email address is scisoorbros@gmail.com. Fill in sender name Jeerimiah Waton. 
The previous actions you have taken: 

[textbox]  Recipient Name -> TYPE: Tim Stebee\n[textbox]  Recipient Email -> TYPE: scisoorbros@gmail.com

For your convinience, I have labeled the candidates with numeric marks and bounding boxes on the screenshot. 

What is the next action you would take?

Return your response as a valid JSON object in the format {output_template}
""".strip()



