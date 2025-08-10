import itertools
from fractions import Fraction

class Math24Calculator:
    def __init__(self):
        self.operations = ['+', '-', '*', '/']
        
    def calculate_24(self, numbers):
        """
        计算24点的所有可能解法
        """
        if len(numbers) != 4:
            return []
            
        solutions = []
        
        # 生成所有数字排列
        for perm in itertools.permutations(numbers):
            # 生成所有运算符组合
            for ops in itertools.product(self.operations, repeat=3):
                # 尝试不同的括号组合
                expressions = self._generate_expressions(perm, ops)
                
                for expr in expressions:
                    try:
                        # 检查表达式是否在计算过程中产生负数
                        if self._has_negative_intermediate(expr):
                            continue
                            
                        if abs(eval(expr) - 24) < 1e-6:
                            solutions.append(expr)
                    except:
                        continue
                        
        # 去重
        return list(set(solutions))
    
    def find_solutions(self, numbers):
        """
        寻找24点解法（与calculate_24相同，为了兼容后端API）
        """
        return self.calculate_24(numbers)
        
    def _has_negative_intermediate(self, expression):
        """
        检查表达式在计算过程中是否会产生负数
        使用递归计算来检查每个中间步骤
        """
        try:
            # 解析表达式并逐步计算
            return self._evaluate_with_negative_check(expression)
        except:
            return True  # 如果解析失败，认为有问题
    
    def _evaluate_with_negative_check(self, expr):
        """
        递归计算表达式，检查每个中间结果是否为负数
        """
        import re
        
        # 移除外层空格
        expr = expr.strip()
        
        # 如果是单个数字，直接返回
        if expr.replace('.', '').replace('-', '').isdigit():
            return float(expr) < 0
        
        # 查找最内层的括号表达式
        innermost = re.search(r'\([^()]+\)', expr)
        if innermost:
            inner_expr = innermost.group(0)[1:-1]  # 去掉括号
            
            # 计算内层表达式
            try:
                result = self._evaluate_simple_expression(inner_expr)
                if result < 0:
                    return True  # 发现负数
                
                # 用结果替换括号表达式，继续检查
                new_expr = expr[:innermost.start()] + str(result) + expr[innermost.end():]
                return self._evaluate_with_negative_check(new_expr)
            except:
                return True
        else:
            # 没有括号，直接计算简单表达式
            try:
                result = self._evaluate_simple_expression(expr)
                return result < 0
            except:
                return True
    
    def _evaluate_simple_expression(self, expr):
        """
        计算简单表达式（不含括号），按运算优先级计算
        """
        import re
        
        # 移除空格
        expr = expr.replace(' ', '')
        
        # 分割数字和运算符
        tokens = re.findall(r'\d+\.?\d*|[+\-*/]', expr)
        
        if len(tokens) < 3:
            return float(tokens[0]) if len(tokens) == 1 else 0
        
        # 转换数字
        numbers = []
        operators = []
        
        for i, token in enumerate(tokens):
            if i % 2 == 0:  # 数字
                numbers.append(float(token))
            else:  # 运算符
                operators.append(token)
        
        # 先处理乘除法
        i = 0
        while i < len(operators):
            if operators[i] in ['*', '/']:
                if operators[i] == '*':
                    result = numbers[i] * numbers[i + 1]
                else:  # 除法
                    if numbers[i + 1] == 0:
                        raise ValueError("除零错误")
                    result = numbers[i] / numbers[i + 1]
                
                # 检查中间结果是否为负数
                if result < 0:
                    raise ValueError("产生负数")
                
                # 替换计算结果
                numbers[i] = result
                numbers.pop(i + 1)
                operators.pop(i)
            else:
                i += 1
        
        # 再处理加减法
        result = numbers[0]
        for i, op in enumerate(operators):
            if op == '+':
                result += numbers[i + 1]
            else:  # 减法
                result -= numbers[i + 1]
                
            # 检查中间结果是否为负数
            if result < 0:
                raise ValueError("产生负数")
        
        return result
        
    def _generate_expressions(self, numbers, ops):
        """
        生成不同括号组合的表达式
        """
        a, b, c, d = numbers
        op1, op2, op3 = ops
        
        expressions = [
            f"(({a} {op1} {b}) {op2} {c}) {op3} {d}",  # ((a op b) op c) op d
            f"({a} {op1} ({b} {op2} {c})) {op3} {d}",  # (a op (b op c)) op d
            f"({a} {op1} {b}) {op2} ({c} {op3} {d})",  # (a op b) op (c op d)
            f"{a} {op1} (({b} {op2} {c}) {op3} {d})",  # a op ((b op c) op d)
            f"{a} {op1} ({b} {op2} ({c} {op3} {d}))",  # a op (b op (c op d))
        ]
        
        return expressions
        
    def solve_from_cards(self, card_detections):
        """
        从检测到的扑克牌中解24点
        """
        if len(card_detections) < 4:
            return [], "需要至少4张牌"
            
        # 提取前4张牌的数值
        numbers = []
        card_names = []
        
        for i, detection in enumerate(card_detections[:4]):
            card_name = detection['card']
            card_names.append(card_name)
            
            # 提取数值
            if card_name.startswith('A'):
                numbers.append(1)  # A当1
            elif card_name.startswith('J'):
                numbers.append(11)
            elif card_name.startswith('Q'):
                numbers.append(12)
            elif card_name.startswith('K'):
                numbers.append(13)
            elif card_name.startswith('10'):
                numbers.append(10)
            else:
                try:
                    numbers.append(int(card_name[0]))
                except:
                    numbers.append(0)
                    
        solutions = self.calculate_24(numbers)
        
        if solutions:
            return solutions, f"使用牌: {', '.join(card_names[:4])}"
        else:
            return [], f"使用牌: {', '.join(card_names[:4])} - 无解"